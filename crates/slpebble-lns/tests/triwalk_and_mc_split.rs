use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use proptest::prelude::*;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{
    CandidateDag, MAX_INSTRUCTIONS, MAX_REGS, Op, Puzzle, ValueDag, checked_apply, verify_dag,
    verify_program,
};
use slpebble_lns::{
    BfsScratch, DeepRebuildCandidate, DeepRebuildHook, LnsWorkspace, TriState, TriwalkConfig,
    mc_split_crossover, mc_split_crossover_any, run_triwalk,
};
use slpebble_mitm_cpu::PathStep;
use slpebble_pebble::{PebbleResult, schedule_tier1a};

fn build_cand(puzzle: &Puzzle, steps: &[(Op, u64, u64, u64)], name: &str) -> CandidateDag {
    let (mut dag, mut map) = ValueDag::with_roots(puzzle);
    for &(op, l, r, out) in steps {
        let eval = checked_apply(op, l, r, puzzle.value_limit).expect("legal step");
        assert_eq!(eval, out);
        let id = dag.push_op(out, op, map[&l], map[&r]);
        map.entry(out).or_insert(id);
    }
    dag.recompute_hashes();
    let PebbleResult::Feasible { program, peak_regs } = schedule_tier1a(puzzle, &dag).unwrap()
    else {
        panic!("expected feasible test candidate");
    };
    verify_program(puzzle, &program).unwrap();
    CandidateDag {
        dag,
        program,
        peak_regs,
        provenance: name.to_owned(),
        discovery_cost_sec: 0.0,
    }
}

#[test]
fn tristate_trial_push_rollback_exact_lifo() {
    let puzzle = Puzzle {
        id: "tw_lifo".to_owned(),
        starting_values: vec![2, 3, 5, 7],
        targets: vec![23, 35, 58],
        value_limit: 10_000,
        registers: 48,
    };
    let init = build_cand(
        &puzzle,
        &[
            (Op::Mul, 5, 7, 35),
            (Op::Mul, 3, 7, 21),
            (Op::Add, 21, 2, 23),
            (Op::Add, 35, 23, 58),
        ],
        "init",
    );
    let mut st = TriState::from_dag(&puzzle, &init.dag);
    let base_snap = st.structural_snapshot();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);

    for _ in 0..100 {
        let mut undos = Vec::new();
        for _ in 0..rng.random_range(1..=4) {
            let v = rng.random_range(1..=200u64);
            if let Some(u) = st.insert_val_trial(v) {
                undos.push(u);
            }
        }
        for u in undos.into_iter().rev() {
            st.rollback_trial(u);
        }
        assert_eq!(st.structural_snapshot(), base_snap);
    }
}

#[test]
fn tristate_implicit_unit_and_no_trivial_mul_one_triples() {
    let puzzle = Puzzle {
        id: "tw_unit".to_owned(),
        starting_values: vec![3, 7],
        targets: vec![8, 22],
        value_limit: 1_000,
        registers: 48,
    };
    let init = build_cand(
        &puzzle,
        &[
            (Op::Div, 3, 3, 1),
            (Op::Add, 7, 1, 8),
            (Op::Mul, 7, 3, 21),
            (Op::Add, 21, 1, 22),
        ],
        "unit_init",
    );
    let st = TriState::from_dag(&puzzle, &init.dag);
    // Zero trivial a * 1 = a triples allowed in TriState.
    for (is_mul, a, b, c) in st.live_triples_values() {
        if is_mul {
            assert!(a >= 2 && b >= 2, "illegal mul-by-1 triple {a}*{b}={c}");
        }
    }

    // Implicit 1 remains reachable even if any non-root intermediate (e.g., 8 or 21) is skipped.
    let mut bfs = BfsScratch::default();
    let ops_base = st.forward_bfs(&[], &mut bfs).expect("base reachable");
    assert!(ops_base <= 4);
    let dag = st.build_value_dag(&puzzle, &bfs).expect("build dag");
    verify_dag(&puzzle, &dag).unwrap();
    // Adding a duplicate removable root-free path for 1 still never binds 1 to a removable operand.
    let mut st2 = TriState::from_dag(&puzzle, &init.dag);
    let _u = st2.insert_val_trial(15).unwrap();
    for (is_mul, a, b, c) in st2.live_triples_values() {
        if is_mul {
            assert!(a >= 2 && b >= 2, "illegal mul-by-1 triple {a}*{b}={c}");
        }
    }
    let _ = st2.forward_bfs(&[], &mut bfs).expect("still reachable");
}

struct MockHook {
    calls: AtomicUsize,
}

impl DeepRebuildHook for MockHook {
    fn rebuild_value(
        &self,
        v_keep: &[u64],
        target: u64,
        value_limit: u64,
        _max_steps: usize,
    ) -> Vec<DeepRebuildCandidate> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if target == 23
            && v_keep.contains(&5)
            && v_keep.contains(&2)
            && checked_apply(Op::Mul, 5, 5, value_limit) == Some(25)
            && checked_apply(Op::Sub, 25, 2, value_limit) == Some(23)
        {
            return vec![DeepRebuildCandidate {
                steps: vec![
                    PathStep {
                        op: Op::Mul,
                        left: 5,
                        right: 5,
                        out: 25,
                    },
                    PathStep {
                        op: Op::Sub,
                        left: 25,
                        right: 2,
                        out: 23,
                    },
                ],
            }];
        }
        Vec::new()
    }
}

#[test]
fn triwalk_reorientation_swap_bridge_and_rebuild_improve_dags() {
    // 1. Re-orientation: Add(3, 7, 10) immediately replaces 5=2+3, 7=5+2, 13=10+3 (3 -> 2 ops).
    let p_reor = Puzzle {
        id: "tw_reor".to_owned(),
        starting_values: vec![2, 3, 10],
        targets: vec![7, 13],
        value_limit: 500,
        registers: 48,
    };
    let init_reor = build_cand(
        &p_reor,
        &[(Op::Add, 2, 3, 5), (Op::Add, 5, 2, 7), (Op::Add, 10, 3, 13)],
        "reor_init",
    );
    let mut ws = LnsWorkspace::default();
    let cfg = TriwalkConfig {
        time_limit_secs: 0.2,
        max_steps: 200,
        p_up_start: 1.0,
        p_up_end: 0.5,
        seed: 7,
        ..TriwalkConfig::default()
    };
    let out_reor = run_triwalk(&p_reor, &init_reor, None, &cfg, &mut ws);
    assert!(out_reor.improved);
    assert_eq!(out_reor.best.program.len(), 2);
    verify_dag(&p_reor, &out_reor.best.dag).unwrap();
    verify_program(&p_reor, &out_reor.best.program).unwrap();

    // 2. Pluggable DeepRebuildHook compresses a 4-op cone down to 2 ops (5*5-2=23).
    let p_hook = Puzzle {
        id: "tw_hook".to_owned(),
        starting_values: vec![2, 3, 5],
        targets: vec![23],
        value_limit: 500,
        registers: 48,
    };
    let init_hook = build_cand(
        &p_hook,
        &[
            (Op::Add, 2, 2, 4),
            (Op::Add, 4, 4, 8),
            (Op::Add, 8, 8, 16),
            (Op::Add, 16, 4, 20),
            (Op::Add, 20, 3, 23),
        ],
        "hook_init",
    );
    let hook = Arc::new(MockHook {
        calls: AtomicUsize::new(0),
    });
    let hook_cfg = TriwalkConfig {
        time_limit_secs: 0.4,
        max_steps: 400,
        seed: 11,
        ..TriwalkConfig::default()
    };
    let out_hook = run_triwalk(&p_hook, &init_hook, Some(hook.as_ref()), &hook_cfg, &mut ws);
    assert!(hook.calls.load(Ordering::Relaxed) > 0);
    assert!(out_hook.improved);
    assert!(out_hook.best.program.len() <= 2);
    verify_dag(&p_hook, &out_hook.best.dag).unwrap();
    verify_program(&p_hook, &out_hook.best.program).unwrap();
}

#[test]
fn mc_split_finds_exact_hybrid_and_breaks_parent_cycles() {
    // 1. Disjoint cheap cones: A is cheap on 20 (2 ops), B is cheap on 42 (2 ops) -> exact hybrid = 4 ops.
    let puzzle = Puzzle {
        id: "mc_hybrid".to_owned(),
        starting_values: vec![2, 3, 5, 7],
        targets: vec![20, 42],
        value_limit: 500,
        registers: 48,
    };
    let cand_a = build_cand(
        &puzzle,
        &[
            (Op::Mul, 2, 5, 10),
            (Op::Mul, 10, 2, 20),
            (Op::Add, 2, 2, 4),
            (Op::Add, 4, 4, 8),
            (Op::Add, 8, 8, 16),
            (Op::Add, 16, 16, 32),
            (Op::Add, 32, 7, 39),
            (Op::Add, 39, 3, 42),
        ],
        "parent_a",
    );
    let cand_b = build_cand(
        &puzzle,
        &[
            (Op::Mul, 2, 3, 6),
            (Op::Mul, 6, 7, 42),
            (Op::Mul, 3, 3, 9),
            (Op::Add, 9, 3, 12),
            (Op::Add, 12, 3, 15),
            (Op::Add, 15, 2, 17),
            (Op::Add, 17, 3, 20),
        ],
        "parent_b",
    );
    let child = mc_split_crossover(&puzzle, &cand_a, &cand_b).expect("exact 4-op hybrid");
    assert_eq!(child.program.len(), 4);
    verify_dag(&puzzle, &child.dag).unwrap();
    verify_program(&puzzle, &child.program).unwrap();

    // 2. Opposite-order cyclic shared intermediates (12 -> 18 in A, 18 -> 12 in B).
    let p_cyc = Puzzle {
        id: "mc_cyc".to_owned(),
        starting_values: vec![2, 3, 6],
        targets: vec![20, 21],
        value_limit: 500,
        registers: 48,
    };
    let cyc_a = build_cand(
        &p_cyc,
        &[
            (Op::Mul, 6, 2, 12),
            (Op::Add, 12, 6, 18),
            (Op::Add, 18, 2, 20),
            (Op::Add, 18, 3, 21),
        ],
        "cyc_a",
    );
    let cyc_b = build_cand(
        &p_cyc,
        &[
            (Op::Mul, 6, 3, 18),
            (Op::Sub, 18, 6, 12),
            (Op::Add, 18, 2, 20),
            (Op::Add, 18, 3, 21),
        ],
        "cyc_b",
    );
    if let Some(c) = mc_split_crossover_any(&p_cyc, &cyc_a, &cyc_b) {
        verify_dag(&p_cyc, &c.dag).unwrap();
        verify_program(&p_cyc, &c.program).unwrap();
    }

    // 3. Multi-instance parent handling never panics or violates DAG/program validity.
    let p_mi = Puzzle {
        id: "mc_mi".to_owned(),
        starting_values: vec![2, 3, 5],
        targets: vec![12, 20],
        value_limit: 500,
        registers: 48,
    };
    let (mut d_mi, m_mi) = ValueDag::with_roots(&p_mi);
    let r2_dup = d_mi.push_op(2, Op::Sub, m_mi[&5], m_mi[&3]);
    let n10 = d_mi.push_op(10, Op::Mul, m_mi[&5], r2_dup);
    let _n12 = d_mi.push_op(12, Op::Add, n10, r2_dup);
    let _n20 = d_mi.push_op(20, Op::Mul, n10, m_mi[&2]);
    d_mi.multi_instance = true;
    d_mi.recompute_hashes();
    let PebbleResult::Feasible {
        program: prog_mi,
        peak_regs: regs_mi,
    } = schedule_tier1a(&p_mi, &d_mi).unwrap()
    else {
        panic!("expected feasible multi-instance");
    };
    let mi_a = CandidateDag {
        dag: d_mi,
        program: prog_mi,
        peak_regs: regs_mi,
        provenance: "mi_a".to_owned(),
        discovery_cost_sec: 0.0,
    };
    let mi_b = build_cand(
        &p_mi,
        &[
            (Op::Mul, 2, 3, 6),
            (Op::Mul, 6, 2, 12),
            (Op::Add, 12, 5, 17),
            (Op::Add, 17, 3, 20),
        ],
        "mi_b",
    );
    if let Some(c) = mc_split_crossover_any(&p_mi, &mi_a, &mi_b) {
        verify_dag(&p_mi, &c.dag).unwrap();
        verify_program(&p_mi, &c.program).unwrap();
    }
}

type StepSeq = Vec<(Op, u64, u64, u64)>;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_triwalk_and_mc_split_always_legal(seed in any::<u64>()) {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let starts = vec![2u64, 3, 5, 7];
        let limit = 5_000u64;

        let build_rand_dag = |r: &mut Xoshiro256PlusPlus| -> (StepSeq, Vec<u64>) {
            let mut vals = starts.clone();
            let mut steps = Vec::new();
            let ops = [Op::Add, Op::Sub, Op::Mul, Op::Div];
            for _ in 0..10 {
                for _attempt in 0..16 {
                    let op = ops[r.random_range(0..4)];
                    let a = vals[r.random_range(0..vals.len())];
                    let b = vals[r.random_range(0..vals.len())];
                    if let Some(out) = checked_apply(op, a, b, limit)
                        && !vals.contains(&out)
                    {
                        vals.push(out);
                        steps.push((op, a, b, out));
                        break;
                    }
                }
            }
            (steps, vals)
        };

        let (steps_a, vals_a) = build_rand_dag(&mut rng);
        if vals_a.len() < 6 {
            return Ok(());
        }
        let t1 = vals_a[vals_a.len() - 1];
        let t2 = vals_a[vals_a.len() - 2];
        let puzzle = Puzzle {
            id: "prop_tw".to_owned(),
            starting_values: starts.clone(),
            targets: vec![t1, t2],
            value_limit: limit,
            registers: MAX_REGS as u8,
        };
        let init_a = build_cand(&puzzle, &steps_a, "prop_a");
        let mut ws = LnsWorkspace::default();
        let tw_cfg = TriwalkConfig {
            time_limit_secs: 0.05,
            max_steps: 120,
            seed,
            ..TriwalkConfig::default()
        };
        let out = run_triwalk(&puzzle, &init_a, None, &tw_cfg, &mut ws);
        prop_assert!(out.best.peak_regs <= MAX_REGS as u8);
        prop_assert!(out.best.program.len() <= MAX_INSTRUCTIONS);
        prop_assert!(out.best.program.len() <= init_a.program.len());
        verify_dag(&puzzle, &out.best.dag).unwrap();
        verify_program(&puzzle, &out.best.program).unwrap();

        if let Some(alt) = out.elites.get(1)
            && let Some(c) = mc_split_crossover_any(&puzzle, &out.best, alt)
        {
            prop_assert!(c.peak_regs <= MAX_REGS as u8);
            prop_assert!(c.program.len() <= MAX_INSTRUCTIONS);
            verify_dag(&puzzle, &c.dag).unwrap();
            verify_program(&puzzle, &c.program).unwrap();
        }
    }
}

#[test]
fn reg_aware_triwalk_zero_overflow_and_bounded_excursions() {
    // 47 roots with a redundant intermediate keeping peak <= 48 while offering swap/rebuild moves.
    let mut starts: Vec<u64> = (0..47u64).map(|i| 10_000 + i * 37).collect();
    starts.sort_unstable();
    let mut steps: Vec<(Op, u64, u64, u64)> = Vec::new();
    let mut acc = starts[0] + starts[1];
    steps.push((Op::Add, starts[0], starts[1], acc));
    let dup = starts[0] + starts[2];
    steps.push((Op::Add, starts[0], starts[2], dup));
    for &s in &starts[2..46] {
        let next = acc + s;
        steps.push((Op::Add, acc, s, next));
        acc = next;
    }
    let next = acc + starts[46];
    steps.push((Op::Add, acc, starts[46], next));
    acc = next;
    let final_val = acc + dup;
    steps.push((Op::Add, acc, dup, final_val));

    let puzzle = Puzzle {
        id: "tw_reg_tight".to_owned(),
        starting_values: starts,
        targets: vec![final_val],
        value_limit: 50_000_000,
        registers: MAX_REGS as u8,
    };
    let init = build_cand(&puzzle, &steps, "reg_tight_init");
    let mut ws = LnsWorkspace::default();

    let cfg_zero = TriwalkConfig {
        time_limit_secs: 0.25,
        max_steps: 250,
        reg_aware: true,
        max_overflow: 0,
        lambda_reg: 0.03,
        seed: 101,
        ..TriwalkConfig::default()
    };
    let out_zero = run_triwalk(&puzzle, &init, None, &cfg_zero, &mut ws);
    assert_eq!(out_zero.overflow_excursions, 0);
    assert!(out_zero.best.peak_regs <= MAX_REGS as u8);
    assert!(out_zero.best.program.len() <= init.program.len());
    verify_dag(&puzzle, &out_zero.best.dag).unwrap();
    verify_program(&puzzle, &out_zero.best.program).unwrap();

    let cfg_ov = TriwalkConfig {
        time_limit_secs: 0.25,
        max_steps: 250,
        reg_aware: true,
        max_overflow: 3,
        lambda_reg: 0.01,
        p_up_start: 0.5,
        p_up_end: 0.05,
        seed: 101,
        ..TriwalkConfig::default()
    };
    let out_ov = run_triwalk(&puzzle, &init, None, &cfg_ov, &mut ws);
    assert!(out_ov.best.peak_regs <= MAX_REGS as u8);
    assert!(out_ov.best.program.len() <= init.program.len());
    verify_dag(&puzzle, &out_ov.best.dag).unwrap();
    verify_program(&puzzle, &out_ov.best.program).unwrap();
}
