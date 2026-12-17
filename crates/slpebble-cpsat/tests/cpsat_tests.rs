//! Integration and property tests for `slpebble-cpsat` hypergraph recombination, SCC cuts, exact pebbling, and tiny/VASC solvers.

use proptest::prelude::*;
use slpebble_core::{
    CandidateDag, NodeId, Op, Puzzle, Reg, ValueDag, checked_apply, verify_dag, verify_program,
};
use slpebble_cpsat::{
    BackendChoice, MineConfig, PebbleOrderOracle, RecombineConfig, SolveConfig,
    recombine_candidates, solve_tiny_exact, solve_vasc_exact,
};
use slpebble_pebble::{ExactOrderOracle, PebbleResult, find_exact_min_peak_bnb, schedule_tier1a};
use slpebble_store::HypergraphBridge;

fn reg(i: u8) -> Reg {
    Reg::new(i).unwrap()
}

fn finish_candidate(puzzle: &Puzzle, mut dag: ValueDag, prov: &str) -> CandidateDag {
    dag.canonicalize(puzzle).unwrap();
    let PebbleResult::Feasible { program, peak_regs } = schedule_tier1a(puzzle, &dag).unwrap()
    else {
        panic!("test candidate infeasible");
    };
    verify_program(puzzle, &program).unwrap();
    CandidateDag {
        dag,
        program,
        peak_regs,
        provenance: prov.to_owned(),
        discovery_cost_sec: 0.0,
    }
}

#[test]
fn cross_candidate_recombination_improves_via_mined_add_and_div_pairs() {
    let puzzle = Puzzle {
        id: "recomb_cross".to_owned(),
        starting_values: vec![100, 107, 131],
        targets: vec![414, 438, 462, 924],
        value_limit: 5_000,
        registers: 48,
    };

    // Cand A (`7` ops): knows optimal 462 -> 924, wastes 1 op building 414 = (207 + 107) + 100.
    let mut dag_a = ValueDag::new();
    let r100 = dag_a.push_root(100, reg(0));
    let r107 = dag_a.push_root(107, reg(1));
    let r131 = dag_a.push_root(131, reg(2));
    let v231 = dag_a.push_op(231, Op::Add, r100, r131); // 1
    let v462 = dag_a.push_op(462, Op::Add, v231, v231); // 2
    let _v924 = dag_a.push_op(924, Op::Add, v462, v462); // 3
    let v207 = dag_a.push_op(207, Op::Add, r100, r107); // 4
    let _v438 = dag_a.push_op(438, Op::Add, v207, v231); // 5
    let v314 = dag_a.push_op(314, Op::Add, v207, r107); // 6
    let _v414 = dag_a.push_op(414, Op::Add, v314, r100); // 7
    let cand_a = finish_candidate(&puzzle, dag_a, "cand_a");
    assert_eq!(cand_a.dag.op_count(), 7);

    // Cand B (`7` ops): knows optimal 414 = 207 + 207, wastes 1 op building 924 = (462 + 231) + 231.
    let mut dag_b = ValueDag::new();
    let r100b = dag_b.push_root(100, reg(0));
    let r107b = dag_b.push_root(107, reg(1));
    let r131b = dag_b.push_root(131, reg(2));
    let v207b = dag_b.push_op(207, Op::Add, r100b, r107b); // 1
    let _v414b = dag_b.push_op(414, Op::Add, v207b, v207b); // 2
    let v231b = dag_b.push_op(231, Op::Add, r100b, r131b); // 3
    let _v438b = dag_b.push_op(438, Op::Add, v207b, v231b); // 4
    let v462b = dag_b.push_op(462, Op::Add, v231b, v231b); // 5
    let v693b = dag_b.push_op(693, Op::Add, v462b, v231b); // 6
    let _v924b = dag_b.push_op(924, Op::Add, v693b, v231b); // 7
    let cand_b = finish_candidate(&puzzle, dag_b, "cand_b");
    assert_eq!(cand_b.dag.op_count(), 7);

    let cfg = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        ..RecombineConfig::default()
    };
    let out = recombine_candidates(&puzzle, &[cand_a, cand_b], &[], &cfg).unwrap();
    assert!(out.improved);
    assert_eq!(out.candidate.dag.op_count(), 6);
    verify_program(&puzzle, &out.candidate.program).unwrap();
}

#[test]
fn mined_divisive_inverse_pairs_rescue_chain() {
    let p_div = Puzzle {
        id: "div_mined".to_owned(),
        starting_values: vec![2, 24, 30],
        targets: vec![5, 6, 8, 48],
        value_limit: 500,
        registers: 48,
    };
    let mut da = ValueDag::new();
    let a2 = da.push_root(2, reg(0));
    let a24 = da.push_root(24, reg(1));
    let a30 = da.push_root(30, reg(2));
    let v6 = da.push_op(6, Op::Sub, a30, a24); // 1
    let _v5 = da.push_op(5, Op::Div, a30, v6); // 2
    let v12 = da.push_op(12, Op::Div, a24, a2); // 3
    let v14 = da.push_op(14, Op::Add, v12, a2); // 4
    let v16 = da.push_op(16, Op::Add, v14, a2); // 5
    da.push_op(8, Op::Div, v16, a2); // 6
    da.push_op(48, Op::Mul, a24, a2); // 7
    let ca = finish_candidate(&p_div, da, "ca");
    assert_eq!(ca.dag.op_count(), 7);

    let cfg = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        ..RecombineConfig::default()
    };
    let out = recombine_candidates(&p_div, &[ca], &[], &cfg).unwrap();
    assert!(out.improved);
    assert_eq!(out.candidate.dag.op_count(), 4);
    verify_program(&p_div, &out.candidate.program).unwrap();
}

#[test]
fn dense_cycle_stress_test_zero_cycles_leaked() {
    // Dense subtraction/division/addition web intentionally permitting floating algebraic cycles
    // such as a <-> b <-> c without roots: test both default rank variables and forced lazy cuts (`scc_rank_limit = 1`).
    let puzzle = Puzzle {
        id: "cycle_stress".to_owned(),
        starting_values: vec![3, 5, 7],
        targets: vec![6, 12, 18, 24],
        value_limit: 200,
        registers: 48,
    };

    let mut dag = ValueDag::new();
    let r3 = dag.push_root(3, reg(0));
    let r5 = dag.push_root(5, reg(1));
    let r7 = dag.push_root(7, reg(2));
    let v2 = dag.push_op(2, Op::Sub, r7, r5);
    let v6 = dag.push_op(6, Op::Mul, r3, v2);
    let v12 = dag.push_op(12, Op::Add, v6, v6);
    let v18 = dag.push_op(18, Op::Add, v12, v6);
    dag.push_op(24, Op::Add, v18, v6);
    let cand = finish_candidate(&puzzle, dag, "base");

    // Inject explicit bridge triangles `12 = 18 - 6` and `6 = 24 - 18` to create dense directed cycles.
    let bridges = vec![
        HypergraphBridge {
            op: Op::Sub,
            left_val: 18,
            right_val: 6,
            result_val: 12,
            provenance: "cyc1".to_owned(),
        },
        HypergraphBridge {
            op: Op::Sub,
            left_val: 24,
            right_val: 6,
            result_val: 18,
            provenance: "cyc2".to_owned(),
        },
        HypergraphBridge {
            op: Op::Div,
            left_val: 24,
            right_val: 4,
            result_val: 6,
            provenance: "cyc3".to_owned(),
        },
    ];

    // Force `scc_rank_limit = 1` so ALL cycle elimination relies on lazy external-support cuts.
    let cfg = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        scc_rank_limit: 1,
        max_cycle_cuts: 32,
        ..RecombineConfig::default()
    };
    let out = recombine_candidates(&puzzle, std::slice::from_ref(&cand), &bridges, &cfg).unwrap();
    verify_dag(&puzzle, &out.candidate.dag).unwrap();
    verify_program(&puzzle, &out.candidate.program).unwrap();

    // Also test upfront SCC rank variables (`scc_rank_limit = 150`).
    let cfg_rank = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        scc_rank_limit: 150,
        ..RecombineConfig::default()
    };
    let out_rank = recombine_candidates(&puzzle, &[cand], &bridges, &cfg_rank).unwrap();
    verify_dag(&puzzle, &out_rank.candidate.dag).unwrap();
    verify_program(&puzzle, &out_rank.candidate.program).unwrap();
}

#[test]
fn pebble_order_oracle_matches_exact_bnb_on_small_dags() {
    let puzzle = Puzzle {
        id: "oracle_small".to_owned(),
        starting_values: vec![2, 3, 5],
        targets: vec![16, 25],
        value_limit: 1_000,
        registers: 48,
    };
    let mut dag = ValueDag::new();
    let r2 = dag.push_root(2, reg(0));
    let r3 = dag.push_root(3, reg(1));
    let r5 = dag.push_root(5, reg(2));
    let v6 = dag.push_op(6, Op::Mul, r2, r3);
    let v8 = dag.push_op(8, Op::Add, v6, r2);
    dag.push_op(16, Op::Add, v8, v8);
    dag.push_op(25, Op::Mul, r5, r5);
    dag.canonicalize(&puzzle).unwrap();

    let (_, exact_min, _) = find_exact_min_peak_bnb(&dag, u8::MAX, false, 50_000);
    let oracle = PebbleOrderOracle {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        max_regs: 48,
    };
    let (order, oracle_peak, optimal) = oracle.find_min_peak_order(&puzzle, &dag).unwrap();
    assert!(optimal);
    assert_eq!(order.len(), dag.op_count());
    assert_eq!(oracle_peak, exact_min);

    // Also confirm infeasible when clamping ceiling strictly below exact_min.
    let tight_oracle = PebbleOrderOracle {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        max_regs: exact_min - 1,
    };
    let (_, _, proven_infeasible) = tight_oracle.find_min_peak_order(&puzzle, &dag).unwrap();
    assert!(proven_infeasible);
}

#[test]
fn pumpkin_tiny_and_vasc_exact_backends_smoke() {
    let puzzle = Puzzle {
        id: "tiny_p".to_owned(),
        starting_values: vec![3],
        targets: vec![1, 2, 5, 8],
        value_limit: 12,
        registers: 48,
    };
    let cfg = SolveConfig {
        time_limit_secs: 1.0,
        num_workers: 1,
        seed: 7,
    };
    let (dag_p, opt_p) = solve_tiny_exact(&puzzle, 8, &BackendChoice::Pumpkin, &cfg).unwrap();
    assert!(opt_p);
    assert_eq!(dag_p.op_count(), 4);
    verify_dag(&puzzle, &dag_p).unwrap();

    // Exponent-space exact VASC for basis [2, 3], targets [[2, 1], [3, 2]] (i.e. 12 and 72).
    let steps = solve_vasc_exact(
        &[2, 3],
        &[vec![2, 1], vec![3, 2]],
        1_000,
        &BackendChoice::Microlp,
        &cfg,
    )
    .unwrap();
    assert!(steps.len() <= 3);
}

#[cfg(feature = "ortools")]
#[test]
fn ortools_backend_solves_recombine_and_tiny_exact() {
    let puzzle = Puzzle {
        id: "ortools_tiny".to_owned(),
        starting_values: vec![3],
        targets: vec![1, 2, 5, 8],
        value_limit: 12,
        registers: 48,
    };
    let cfg = SolveConfig {
        time_limit_secs: 1.0,
        num_workers: 2,
        seed: 1,
    };
    let (dag, opt) = solve_tiny_exact(&puzzle, 8, &BackendChoice::OrTools, &cfg).unwrap();
    assert!(opt);
    assert_eq!(dag.op_count(), 4);
    verify_dag(&puzzle, &dag).unwrap();
}

#[test]
fn rins_and_clustered_recombination_improve_multi_target_dags() {
    // 10 distinct targets so `cluster_window = 4, cluster_stride = 3` exercises multi-window splicing + RINS.
    let puzzle = Puzzle {
        id: "rins_cluster".to_owned(),
        starting_values: vec![100, 107],
        targets: vec![207, 414, 621, 828, 1035, 1242, 1449, 1656, 1863, 2070],
        value_limit: 50_000,
        registers: 48,
    };

    // Cand 1 knows clean multiples up to 1449, wasteful on upper 3; Cand 2 knows clean 1656..2070, wasteful on 414..621.
    let mut d1 = ValueDag::new();
    let r0 = d1.push_root(100, reg(0));
    let r1 = d1.push_root(107, reg(1));
    let v207 = d1.push_op(207, Op::Add, r0, r1);
    let mut chain = v207;
    let mut cur_val = 207u64;
    for k in 2u64..=10 {
        if k >= 9 {
            let p1 = d1.push_op(cur_val + 100, Op::Add, chain, r0);
            cur_val += 207;
            chain = d1.push_op(cur_val, Op::Add, p1, r1);
        } else {
            cur_val += 207;
            chain = d1.push_op(cur_val, Op::Add, chain, v207);
        }
    }
    let c1 = finish_candidate(&puzzle, d1, "c1");

    let mut d2 = ValueDag::new();
    let r0b = d2.push_root(100, reg(0));
    let r1b = d2.push_root(107, reg(1));
    let v207b = d2.push_op(207, Op::Add, r0b, r1b);
    let mut chain_b = v207b;
    let mut cur_b = 207u64;
    for k in 2u64..=10 {
        if k <= 3 {
            let p1 = d2.push_op(cur_b + 100, Op::Add, chain_b, r0b);
            cur_b += 207;
            chain_b = d2.push_op(cur_b, Op::Add, p1, r1b);
        } else {
            cur_b += 207;
            chain_b = d2.push_op(cur_b, Op::Add, chain_b, v207b);
        }
    }
    let c2 = finish_candidate(&puzzle, d2, "c2");

    let cfg = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        rins_op_threshold: 5,
        cluster_window: 4,
        cluster_stride: 3,
        ..RecombineConfig::default()
    };
    let out = recombine_candidates(&puzzle, &[c1, c2], &[], &cfg).unwrap();
    assert!(out.improved);
    assert_eq!(out.candidate.dag.op_count(), 10);
    verify_program(&puzzle, &out.candidate.program).unwrap();
}

#[test]
fn anchored_cluster_sweep_preserves_over_48_context_values_and_splices_cleanly() {
    // 60 targets (exceeding MAX_REGS = 48) where Stage 1 RINS holds `rins_op_threshold = 999` skipped
    // OR window sweep specifically stitches `window_targets` against > 50 outside anchors.
    let mut targets = Vec::with_capacity(60);
    for k in 1u64..=60 {
        targets.push(207 * k);
    }
    let puzzle = Puzzle {
        id: "anchor_60".to_owned(),
        starting_values: vec![100, 107],
        targets: targets.clone(),
        value_limit: 50_000,
        registers: 48,
    };

    // Cand 1 is bloated on targets 55..60; Cand 2 is bloated on targets 1..5.
    let mut d1 = ValueDag::new();
    let r0 = d1.push_root(100, reg(0));
    let r1 = d1.push_root(107, reg(1));
    let v207 = d1.push_op(207, Op::Add, r0, r1);
    let mut c = v207;
    let mut val = 207u64;
    for k in 2u64..=60 {
        if k >= 56 {
            let p = d1.push_op(val + 100, Op::Add, c, r0);
            val += 207;
            c = d1.push_op(val, Op::Add, p, r1);
        } else {
            val += 207;
            c = d1.push_op(val, Op::Add, c, v207);
        }
    }
    let cand1 = finish_candidate(&puzzle, d1, "cand1");

    let mut d2 = ValueDag::new();
    let r0b = d2.push_root(100, reg(0));
    let r1b = d2.push_root(107, reg(1));
    let v207b = d2.push_op(207, Op::Add, r0b, r1b);
    let mut cb = v207b;
    let mut valb = 207u64;
    for k in 2u64..=60 {
        if k <= 4 {
            let p = d2.push_op(valb + 100, Op::Add, cb, r0b);
            valb += 207;
            cb = d2.push_op(valb, Op::Add, p, r1b);
        } else {
            valb += 207;
            cb = d2.push_op(valb, Op::Add, cb, v207b);
        }
    }
    let cand2 = finish_candidate(&puzzle, d2, "cand2");

    // Force `extra_roots` (> 48 distinct values) via `UnionHypergraph::build_with_anchors`.
    let anchors: Vec<u64> = targets[..52].to_vec();
    let win_targets: Vec<u64> = targets[52..].to_vec();
    let hg_anchor = slpebble_cpsat::UnionHypergraph::build_with_anchors(
        &puzzle,
        &anchors,
        Some(&win_targets),
        &[&cand1.dag, &cand2.dag],
        &[],
        &MineConfig {
            include_reverse_edges: false,
            enable_bridges: false,
            ..MineConfig::default()
        },
    );
    for &a in &anchors {
        let idx = hg_anchor.node_of(a).expect("anchor >= 48 must survive");
        assert!(hg_anchor.nodes[idx].is_root);
    }

    let cfg = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        cluster_window: 24,
        cluster_stride: 16,
        ..RecombineConfig::default()
    };
    let out = recombine_candidates(&puzzle, &[cand1, cand2], &[], &cfg).unwrap();
    assert!(out.improved);
    assert_eq!(out.candidate.dag.op_count(), 60);
    verify_program(&puzzle, &out.candidate.program).unwrap();
}

#[test]
fn two_cycle_ban_and_deadline_respected() {
    let puzzle = Puzzle {
        id: "twocyc_dl".to_owned(),
        starting_values: vec![3, 5, 11],
        targets: vec![8, 16, 22, 30],
        value_limit: 500,
        registers: 48,
    };
    let mut d = ValueDag::new();
    let r3 = d.push_root(3, reg(0));
    let r5 = d.push_root(5, reg(1));
    let r11 = d.push_root(11, reg(2));
    let v8 = d.push_op(8, Op::Add, r3, r5);
    let _v16 = d.push_op(16, Op::Add, v8, v8);
    let v22 = d.push_op(22, Op::Add, r11, r11);
    let _v30 = d.push_op(30, Op::Add, v22, v8);
    let cand = finish_candidate(&puzzle, d, "base");

    let t0 = std::time::Instant::now();
    let cfg = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 0.4,
        scc_rank_limit: 1,
        ..RecombineConfig::default()
    };
    let out = recombine_candidates(&puzzle, &[cand], &[], &cfg).unwrap();
    assert!(t0.elapsed().as_secs_f64() < 2.0);
    verify_dag(&puzzle, &out.candidate.dag).unwrap();
    verify_program(&puzzle, &out.candidate.program).unwrap();
}

proptest! {
    #[test]
    fn recombined_random_dags_always_verify(
        starts in prop::collection::vec(2u64..20, 2..=4),
        seed_ops in prop::collection::vec((0usize..32, 0usize..32, 0usize..4), 8..20)
    ) {
        let vl = 10_000u64;
        let mut puzzle = Puzzle {
            id: "recomb_prop".to_owned(),
            starting_values: starts,
            targets: vec![],
            value_limit: vl,
            registers: 48,
        };
        let (mut d1, _) = ValueDag::with_roots(&puzzle);
        let (mut d2, _) = ValueDag::with_roots(&puzzle);
        for (idx, (a, b, op_i)) in seed_ops.into_iter().enumerate() {
            let op = match op_i {
                0 => Op::Add,
                1 => Op::Sub,
                2 => Op::Mul,
                _ => Op::Div,
            };
            let target_dag = if idx % 2 == 0 { &mut d1 } else { &mut d2 };
            let n = target_dag.nodes.len();
            let la = NodeId((a % n) as u32);
            let lb = NodeId((b % n) as u32);
            if let Some(val) = checked_apply(op, target_dag.nodes[la.index()].val, target_dag.nodes[lb.index()].val, vl) {
                target_dag.push_op(val, op, la, lb);
            }
        }
        let mut targets: Vec<u64> = d1
            .nodes
            .iter()
            .chain(d2.nodes.iter())
            .filter_map(|n| (!puzzle.starting_values.contains(&n.val)).then_some(n.val))
            .collect();
        targets.sort_unstable();
        targets.dedup();
        if targets.is_empty() {
            return Ok(());
        }
        // Keep only targets reachable in BOTH DAGs by inserting missing into other trivially if desired;
        // easier: only keep targets present in d1!
        let d1_vals: std::collections::HashSet<u64> = d1.nodes.iter().map(|n| n.val).collect();
        let shared: Vec<u64> = targets.into_iter().filter(|v| d1_vals.contains(v)).take(4).collect();
        if shared.is_empty() {
            return Ok(());
        }
        puzzle.targets = shared;

        let mut cands = Vec::new();
        d1.canonicalize(&puzzle).unwrap();
        if let PebbleResult::Feasible { program, peak_regs } = schedule_tier1a(&puzzle, &d1).unwrap() {
            cands.push(CandidateDag {
                dag: d1,
                program,
                peak_regs,
                provenance: "p1".to_owned(),
                discovery_cost_sec: 0.0,
            });
        }
        let d2_vals: std::collections::HashSet<u64> = d2.nodes.iter().map(|n| n.val).collect();
        if puzzle.targets.iter().all(|t| d2_vals.contains(t)) {
            d2.canonicalize(&puzzle).unwrap();
            if let PebbleResult::Feasible { program, peak_regs } = schedule_tier1a(&puzzle, &d2).unwrap() {
                cands.push(CandidateDag {
                    dag: d2,
                    program,
                    peak_regs,
                    provenance: "p2".to_owned(),
                    discovery_cost_sec: 0.0,
                });
            }
        }
        if cands.is_empty() {
            return Ok(());
        }
        let cfg = RecombineConfig {
            backend: BackendChoice::Microlp,
            time_limit_secs: 0.5,
            mine: MineConfig {
                enable_bridges: false,
                ..MineConfig::default()
            },
            ..RecombineConfig::default()
        };
        let out = recombine_candidates(&puzzle, &cands, &[], &cfg).unwrap();
        verify_dag(&puzzle, &out.candidate.dag).unwrap();
        verify_program(&puzzle, &out.candidate.program).unwrap();
    }
}
