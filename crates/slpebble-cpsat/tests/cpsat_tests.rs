//! Integration and property tests for `slpebble-cpsat` hypergraph recombination, SCC cuts, exact pebbling, and tiny/VASC solvers.

use proptest::prelude::*;
use slpebble_core::{
    CandidateDag, NodeId, Op, Puzzle, Reg, ValueDag, checked_apply, verify_dag, verify_program,
};
use slpebble_cpsat::{
    BackendChoice, ExactModel, ExactSolverBackend, MicrolpBackend, MineConfig, PebbleOrderOracle,
    RecombineConfig, SolveConfig, SolveStatus, UnionHypergraph, recombine_candidates,
    solve_tiny_exact, solve_vasc_exact,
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

#[test]
fn hypergraph_split_budget_truncation_self_loop_and_bridges() {
    // 1. Split Add/Sub vs Mul/Div budget + truncation flag.
    let p_split = Puzzle {
        id: "hg_split".to_owned(),
        starting_values: vec![2, 3, 5, 7, 11],
        targets: vec![5, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 21, 35],
        value_limit: 1_000,
        registers: 48,
    };
    let (mut dag_split, map_split) = ValueDag::with_roots(&p_split);
    // Build a valid DAG covering dense additive values plus product target 35.
    let n8 = dag_split.push_op(8, Op::Add, map_split[&3], map_split[&5]);
    let n9 = dag_split.push_op(9, Op::Add, map_split[&2], map_split[&7]);
    let n10 = dag_split.push_op(10, Op::Add, map_split[&3], map_split[&7]);
    let n12 = dag_split.push_op(12, Op::Add, map_split[&5], map_split[&7]);
    let n13 = dag_split.push_op(13, Op::Add, map_split[&2], map_split[&11]);
    let n14 = dag_split.push_op(14, Op::Add, map_split[&3], map_split[&11]);
    let n15 = dag_split.push_op(15, Op::Mul, map_split[&3], map_split[&5]);
    let n16 = dag_split.push_op(16, Op::Add, map_split[&5], map_split[&11]);
    let n17 = dag_split.push_op(17, Op::Add, n8, n9);
    let n18 = dag_split.push_op(18, Op::Add, map_split[&7], map_split[&11]);
    let n21 = dag_split.push_op(21, Op::Mul, map_split[&3], map_split[&7]);
    let n35 = dag_split.push_op(35, Op::Mul, map_split[&5], map_split[&7]);
    let _ = (n10, n12, n13, n14, n15, n16, n17, n18, n21, n35);
    let mine_split = MineConfig {
        max_mine_nodes: 256,
        max_mined_edges: 6,
        max_bridge_nodes: 0,
        enable_bridges: false,
        include_reverse_edges: false,
    };
    let hg_split = UnionHypergraph::build(&p_split, &[&dag_split], &[], &mine_split);
    assert!(hg_split.truncated);
    assert!(
        hg_split.edges.iter().any(|e| e.provenance == "mined_add"),
        "expected additive mined edges"
    );
    assert!(
        hg_split.edges.iter().any(|e| e.provenance == "mined_mul"),
        "multiplicative mining must not be starved by additive edges"
    );

    // 2. Self-loop ops in ValueDag are skipped cleanly by dag_edge_indices.
    let p_self = Puzzle {
        id: "hg_self".to_owned(),
        starting_values: vec![1, 5],
        targets: vec![5, 10],
        value_limit: 100,
        registers: 48,
    };
    let (mut dag_self, map_self) = ValueDag::with_roots(&p_self);
    let dup5 = dag_self.push_op(5, Op::Mul, map_self[&5], map_self[&1]);
    let _n10 = dag_self.push_op(10, Op::Add, dup5, map_self[&5]);
    dag_self.multi_instance = true;
    dag_self.recompute_hashes();
    let hg_self = UnionHypergraph::build(
        &p_self,
        &[&dag_self],
        &[],
        &MineConfig {
            enable_bridges: false,
            ..MineConfig::default()
        },
    );
    assert!(hg_self.dag_edge_indices(&dag_self).is_some());

    // 3. mine_one_node_bridges discovers p / z = w and deduplicates identical consumers w.
    let p_br = Puzzle {
        id: "hg_div_bridge".to_owned(),
        starting_values: vec![2, 6, 24],
        targets: vec![3, 16, 18],
        value_limit: 200,
        registers: 48,
    };
    let (mut dag_br, map_br) = ValueDag::with_roots(&p_br);
    // Construct w1=3 (two redundant paths), w2=16, and w3=18 all referencing missing z=8 (not in dag_br):
    // Actually w1=3 requires z=8 (since 24 / 8 = 3 via p / z = w inverse) -> put another consumer w2=16 via 2*8=16.
    let four_a = dag_br.push_op(4, Op::Sub, map_br[&6], map_br[&2]);
    let ten_a = dag_br.push_op(10, Op::Add, map_br[&6], four_a);
    let twelve = dag_br.push_op(12, Op::Add, map_br[&6], map_br[&6]);
    let _t3 = dag_br.push_op(3, Op::Div, map_br[&6], map_br[&2]);
    let _t16 = dag_br.push_op(16, Op::Add, ten_a, map_br[&6]);
    let _t18 = dag_br.push_op(18, Op::Add, twelve, map_br[&6]);
    dag_br.recompute_hashes();
    let hg_br = UnionHypergraph::build(
        &p_br,
        &[&dag_br],
        &[],
        &MineConfig {
            max_bridge_nodes: 32,
            enable_bridges: true,
            include_reverse_edges: false,
            ..MineConfig::default()
        },
    );
    assert!(
        hg_br.edges.iter().any(|e| e.op == Op::Div
            && hg_br.nodes[e.left].val == 24
            && hg_br.nodes[e.right].val == 8
            && hg_br.nodes[e.head].val == 3),
        "expected p / z = w bridge 24 / 8 = 3"
    );

    // Distinct consumer deduplication: duplicate nodes of value 3 alone must NOT count as 2 consumers.
    let p_dup_w = Puzzle {
        id: "hg_dup_w".to_owned(),
        starting_values: vec![2, 6, 24],
        targets: vec![3],
        value_limit: 200,
        registers: 48,
    };
    let (mut d_dup, m_dup) = ValueDag::with_roots(&p_dup_w);
    let n1 = d_dup.push_op(1, Op::Div, m_dup[&2], m_dup[&2]);
    let _w_a = d_dup.push_op(3, Op::Add, n1, m_dup[&2]);
    let _w_b = d_dup.push_op(3, Op::Div, m_dup[&6], m_dup[&2]);
    d_dup.multi_instance = true;
    d_dup.recompute_hashes();
    let hg_dup = UnionHypergraph::build(
        &p_dup_w,
        &[&d_dup],
        &[],
        &MineConfig {
            max_bridge_nodes: 32,
            enable_bridges: true,
            include_reverse_edges: false,
            ..MineConfig::default()
        },
    );
    assert!(
        !hg_dup.edges.iter().any(|e| {
            e.provenance == "mined_bridge"
                && hg_dup.nodes[e.head].val == 3
                && (hg_dup.nodes[e.left].val == 8 || hg_dup.nodes[e.right].val == 8)
        }),
        "duplicate w=3 nodes must only count as 1 distinct consumer"
    );
}

#[test]
fn recombine_stage3_rotating_window_and_multi_instance_outside_needed() {
    // Part A: Stage 3 rotates past target index 103 cleanly on a clean single-instance DAG where Stage 1/2
    // have max_mined_edges=0 and no duplicate-value merges.
    let mut targets = Vec::with_capacity(108);
    for i in 0u64..108 {
        targets.push(200 + i * 2);
    }
    targets[106] = targets[105] + 5; // 415
    targets[107] = targets[105] + 8; // 418
    let puzzle = Puzzle {
        id: "stage3_rot".to_owned(),
        starting_values: vec![2, 3, 5],
        targets: targets.clone(),
        value_limit: 50_000,
        registers: 48,
    };

    let (mut dag, map) = ValueDag::with_roots(&puzzle);
    let n10 = dag.push_op(10, Op::Mul, map[&2], map[&5]);
    let n100 = dag.push_op(100, Op::Mul, n10, n10);
    let mut prev = dag.push_op(200, Op::Add, n100, n100);
    let mut by_val: std::collections::HashMap<u64, NodeId> = std::collections::HashMap::new();
    by_val.insert(targets[0], prev);
    for (idx, &t) in targets.iter().enumerate().skip(1) {
        if idx == 106 {
            let tmp = dag.push_op(targets[105] + 2, Op::Add, by_val[&targets[105]], map[&2]);
            let node = dag.push_op(t, Op::Add, tmp, map[&3]);
            by_val.insert(t, node);
        } else if idx == 107 {
            let tmp = dag.push_op(targets[105] + 3, Op::Add, by_val[&targets[105]], map[&3]);
            let node = dag.push_op(t, Op::Add, tmp, map[&5]);
            by_val.insert(t, node);
        } else {
            let base = prev;
            let diff = t - dag.nodes[base.index()].val;
            let diff_id = map.get(&diff).copied().unwrap_or(map[&2]);
            let node = dag.push_op(t, Op::Add, base, diff_id);
            by_val.insert(t, node);
            prev = node;
        }
    }
    dag.canonicalize(&puzzle).unwrap();
    verify_dag(&puzzle, &dag).unwrap();
    let PebbleResult::Feasible { program, peak_regs } = schedule_tier1a(&puzzle, &dag).unwrap()
    else {
        panic!("expected feasible 108-target DAG");
    };
    let cand = CandidateDag {
        dag,
        program,
        peak_regs,
        provenance: "init".to_owned(),
        discovery_cost_sec: 0.0,
    };
    let before_ops = cand.program.len();

    let cfg = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 2.0,
        cluster_window: 6,
        cluster_stride: 4,
        max_cluster_windows: 2,
        seed: 26, // 26 * 4 = 104 >= 103
        mine: MineConfig {
            max_mine_nodes: 2_500,
            max_mined_edges: 0,
            max_bridge_nodes: 0,
            enable_bridges: false,
            include_reverse_edges: false,
        },
        ..RecombineConfig::default()
    };
    let out = recombine_candidates(&puzzle, &[cand], &[], &cfg).unwrap();
    assert!(
        out.improved,
        "Stage 3 rotated window past index 103 should improve"
    );
    assert_eq!(out.stage_won, 3);
    assert!(out.candidate.program.len() < before_ops);
    verify_dag(&puzzle, &out.candidate.dag).unwrap();
    verify_program(&puzzle, &out.candidate.program).unwrap();

    // Part B: `outside_needed` preserves `multi_instance` recomputed nodes by `NodeId` during Stage 3.
    let p_mi = Puzzle {
        id: "stage3_mi_outside".to_owned(),
        starting_values: vec![2, 3, 5],
        targets: vec![10, 12, 14, 16, 18, 20, 22, 24, 29],
        value_limit: 500,
        registers: 48,
    };
    let (mut d_mi, m_mi) = ValueDag::with_roots(&p_mi);
    let sv_recomp = d_mi.push_op(2, Op::Sub, m_mi[&5], m_mi[&3]);
    let n10_mi = d_mi.push_op(10, Op::Mul, m_mi[&2], m_mi[&5]);
    // Outside target 12 depends specifically on `sv_recomp` (`NodeId`, not root 2).
    let n12_mi = d_mi.push_op(12, Op::Add, n10_mi, sv_recomp);
    let n14_mi = d_mi.push_op(14, Op::Add, n12_mi, m_mi[&2]);
    let n16_mi = d_mi.push_op(16, Op::Add, n14_mi, m_mi[&2]);
    let n18_mi = d_mi.push_op(18, Op::Add, n16_mi, m_mi[&2]);
    let n20_mi = d_mi.push_op(20, Op::Add, n18_mi, m_mi[&2]);
    let n22_mi = d_mi.push_op(22, Op::Add, n20_mi, m_mi[&2]);
    let n24_mi = d_mi.push_op(24, Op::Add, n22_mi, m_mi[&2]);
    let n26_mi = d_mi.push_op(26, Op::Add, n24_mi, m_mi[&2]);
    let _n29_mi = d_mi.push_op(29, Op::Add, n26_mi, m_mi[&3]);
    d_mi.multi_instance = true;
    d_mi.recompute_hashes();
    let PebbleResult::Feasible {
        program: p_mi_prog,
        peak_regs: p_mi_peak,
    } = schedule_tier1a(&p_mi, &d_mi).unwrap()
    else {
        panic!("expected feasible multi_instance DAG");
    };
    let c_mi = CandidateDag {
        dag: d_mi,
        program: p_mi_prog,
        peak_regs: p_mi_peak,
        provenance: "mi_init".to_owned(),
        discovery_cost_sec: 0.0,
    };
    let cfg_mi = RecombineConfig {
        backend: BackendChoice::Microlp,
        time_limit_secs: 1.5,
        cluster_window: 4,
        cluster_stride: 2,
        max_cluster_windows: 2,
        seed: 2, // covers [18, 20, 22, 24] / [22, 24, 29, 10] while 12 stays outside
        mine: MineConfig {
            max_mine_nodes: 2_500,
            max_mined_edges: 0,
            max_bridge_nodes: 0,
            enable_bridges: false,
            include_reverse_edges: false,
        },
        ..RecombineConfig::default()
    };
    let out_mi = recombine_candidates(&p_mi, &[c_mi], &[], &cfg_mi).unwrap();
    assert!(out_mi.improved);
    verify_dag(&p_mi, &out_mi.candidate.dag).unwrap();
    verify_program(&p_mi, &out_mi.candidate.program).unwrap();
}

#[test]
fn tiny_exact_deterministic_unit_and_vasc_overshoot_guards() {
    let cfg = SolveConfig::default();
    let p_unit = Puzzle {
        id: "tiny_div_unit".to_owned(),
        starting_values: vec![7],
        targets: vec![1],
        value_limit: 100,
        registers: 48,
    };
    let (dag, opt) =
        solve_tiny_exact(&p_unit, 1, &BackendChoice::Microlp, &cfg).expect("tiny unit");
    assert!(opt);
    assert_eq!(dag.op_count(), 1);
    verify_dag(&p_unit, &dag).unwrap();

    // VASC rejects basis entries <= 1.
    assert!(solve_vasc_exact(&[1, 2], &[vec![1, 3]], 100, &BackendChoice::Microlp, &cfg).is_none());

    let vasc_cfg = SolveConfig {
        time_limit_secs: 2.0,
        num_workers: 1,
        seed: 42,
    };
    // Verify 1D VASC solutions replay legally and respect value_limit overshoot bounds.
    let s7 = solve_vasc_exact(
        &[2],
        &[vec![7]],
        1u64 << 8,
        &BackendChoice::Microlp,
        &vasc_cfg,
    )
    .expect("vasc microlp 7");
    assert_eq!(s7.len(), 4);

    let s15_over = solve_vasc_exact(
        &[2],
        &[vec![15]],
        1u64 << 16,
        &BackendChoice::Pumpkin,
        &vasc_cfg,
    )
    .expect("vasc overshoot on 15");
    assert_eq!(s15_over.len(), 5);
    assert_eq!(s15_over.last().unwrap().result_exp, vec![15]);

    let s15_lim = solve_vasc_exact(
        &[2],
        &[vec![15]],
        1u64 << 15,
        &BackendChoice::Pumpkin,
        &vasc_cfg,
    )
    .expect("vasc limit on 15");
    assert_eq!(s15_lim.len(), 5);
    assert!(s15_lim.iter().all(|s| s.result_exp[0] <= 15));

    let s15_ml = solve_vasc_exact(
        &[2],
        &[vec![15]],
        1u64 << 16,
        &BackendChoice::Microlp,
        &vasc_cfg,
    )
    .expect("vasc microlp overshoot 15");
    assert_eq!(s15_ml.len(), 5);

    #[cfg(feature = "ortools")]
    {
        let ortools_cfg = SolveConfig {
            time_limit_secs: 5.0,
            num_workers: 2,
            seed: 42,
        };
        let s31 = solve_vasc_exact(
            &[2],
            &[vec![31]],
            1u64 << 32,
            &BackendChoice::OrTools,
            &ortools_cfg,
        )
        .expect("vasc ortools overshoot 31");
        assert_eq!(s31.len(), 6);
        assert!(s31.iter().any(|s| !s.is_add));
    }
}

#[test]
fn backend_partial_warm_start_and_empty_constraints() {
    let mut model = ExactModel::new();
    let x0 = model.add_binary();
    let x1 = model.add_binary();
    let x2 = model.add_binary();
    model.add_ge(vec![(x0, 1), (x1, 1)], 1);
    model.add_ge(vec![(x1, 1), (x2, 1)], 1);
    model.set_objective(vec![(x0, 1), (x1, 1), (x2, 1)]);
    // Partial warm start covering only x1, plus duplicate/out-of-bounds hints.
    model.add_hint(x1, 1);
    model.add_hint(x1, 1);
    model.add_hint(99, 0);

    let cfg = SolveConfig::default();
    let out = MicrolpBackend.solve(&model, &cfg).unwrap();
    assert_eq!(out.status, SolveStatus::Optimal);
    assert_eq!(out.values, vec![0, 1, 0]);
    assert!(out.best_bound.is_some());
}

#[cfg(feature = "ortools")]
#[test]
fn ortools_backend_handles_empty_constraints_dup_hints_and_high_seed() {
    use slpebble_cpsat::OrToolsBackend;

    let mut m_sat = ExactModel::new();
    let x = m_sat.add_binary();
    m_sat.add_le(Vec::new(), 0);
    m_sat.add_eq(Vec::new(), 0);
    m_sat.add_ge(vec![(x, 1)], 1);
    m_sat.set_objective(vec![(x, 1)]);
    m_sat.add_hint(x, 0);
    m_sat.add_hint(x, 1);
    let cfg = SolveConfig {
        time_limit_secs: 2.0,
        num_workers: 1,
        seed: 0x8000_002A,
    };
    let out = OrToolsBackend.solve(&m_sat, &cfg).unwrap();
    assert_eq!(out.status, SolveStatus::Optimal);
    assert_eq!(out.values, vec![1]);

    let mut m_unsat = ExactModel::new();
    let _y = m_unsat.add_binary();
    m_unsat.add_le(Vec::new(), -1);
    let out_unsat = OrToolsBackend.solve(&m_unsat, &cfg).unwrap();
    assert_eq!(out_unsat.status, SolveStatus::Infeasible);
}
