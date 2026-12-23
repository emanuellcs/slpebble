use proptest::prelude::*;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{
    CandidateDag, MAX_INSTRUCTIONS, MAX_REGS, NodeId, Op, Puzzle, Reg, ValueDag, checked_apply,
    verify_dag, verify_program,
};
use slpebble_lns::{
    EliteArchive, LnsOpKind, LnsWorkspace, MemeticConfig, compute_cone_costs, egraph_rewrite,
    finalize_candidate, hub_perturb, joint_cone_cut, prune_and_squeeze, rewrite_subdag_egraph,
    rewrite_subdag_egraph_with, run_memetic, run_single_operator, saturate_and_extract_expr,
    window_order_beam, window_order_beam_with,
};
use slpebble_pebble::{DEFAULT_MAX_SPLITS, rematerialize_bottleneck};

fn reg(i: u8) -> Reg {
    Reg::new(i).expect("valid reg")
}

fn build_cand_from_steps(
    puzzle: &Puzzle,
    steps: &[(Op, u64, u64, u64)],
    name: &str,
) -> CandidateDag {
    let (mut dag, mut map) = ValueDag::with_roots(puzzle);
    for &(op, l, r, out) in steps {
        let lid = map[&l];
        let rid = map[&r];
        let eval = checked_apply(op, l, r, puzzle.value_limit).expect("legal step");
        assert_eq!(eval, out);
        let oid = dag.push_op(out, op, lid, rid);
        map.insert(out, oid);
    }
    dag.recompute_hashes();
    finalize_candidate(puzzle, dag, name, 0.0).expect("valid 48-reg candidate")
}

#[test]
fn egraph_rejects_illegal_negative_division_and_transient_overshoot() {
    let ctx = [10u64, 3, 40, 50, 60];
    assert!(saturate_and_extract_expr("(- 30 50)", &ctx, 100).is_none());
    assert!(saturate_and_extract_expr("(- 40 40)", &ctx, 100).is_none());
    assert!(saturate_and_extract_expr("(/ 10 3)", &ctx, 100).is_none());

    // (+ (- 60 40) 50) == 70 is legal under value_limit = 100, while reassociation
    // (- (+ 60 50) 40) overflows transiently to 110 > 100 and must be rejected.
    assert!(saturate_and_extract_expr("(- (+ 60 50) 40)", &ctx, 100).is_none());
    let legal = saturate_and_extract_expr("(+ (- 60 40) 50)", &ctx, 100)
        .expect("legal expression extracts cleanly");
    assert_eq!(legal.0, 2);
    assert!(!legal.1.contains("(+ 60 50)"));

    // Factoring (* a b) + (* a c) -> (* a (+ b c)) strictly reduces op count (3 -> 2).
    let puzzle = Puzzle {
        id: "eg_factor".to_owned(),
        starting_values: vec![13, 17, 19],
        targets: vec![13 * (17 + 19)],
        value_limit: 10_000,
        registers: 48,
    };
    let mut dag = ValueDag::new();
    let r0 = dag.push_root(13, reg(0));
    let r1 = dag.push_root(17, reg(1));
    let r2 = dag.push_root(19, reg(2));
    let m1 = dag.push_op(13 * 17, Op::Mul, r0, r1);
    let m2 = dag.push_op(13 * 19, Op::Mul, r0, r2);
    dag.push_op(13 * 17 + 13 * 19, Op::Add, m1, m2);
    dag.recompute_hashes();
    assert_eq!(dag.op_count(), 3);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
    let res = egraph_rewrite(&puzzle, &dag, &mut rng);
    let improved = res.candidate.expect("egraph factors distributive form");
    assert_eq!(improved.program.len(), 2);
    verify_program(&puzzle, &improved.program).unwrap();
}

#[test]
fn multi_instance_register_split_preserved_across_lns_and_memetic() {
    let starts: Vec<u64> = (0u64..47).map(|i| 100_000 + i * 100).collect();
    let mut dag = ValueDag::new();
    let roots: Vec<NodeId> = starts
        .iter()
        .enumerate()
        .map(|(i, &v)| dag.push_root(v, reg(i as u8)))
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
        id: "lns_multi_split".to_owned(),
        starting_values: starts,
        targets: vec![tail_val],
        value_limit: 20_000_000_000,
        registers: 48,
    };
    let (split_dag, res) =
        rematerialize_bottleneck(&puzzle, &dag, None, DEFAULT_MAX_SPLITS).unwrap();
    assert!(split_dag.multi_instance);
    let (prog, peak) = res.into_program().unwrap();
    assert!(peak <= 48);

    let cand = CandidateDag {
        dag: split_dag.clone(),
        program: prog,
        peak_regs: peak,
        provenance: "tier2b_init".to_owned(),
        discovery_cost_sec: 0.0,
    };

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let eg = egraph_rewrite(&puzzle, &split_dag, &mut rng);
    if let Some(c) = eg.candidate {
        assert!(c.peak_regs <= 48);
        verify_program(&puzzle, &c.program).unwrap();
    }

    let pruned = prune_and_squeeze(&puzzle, &split_dag);
    if let Some(c) = pruned.candidate {
        assert!(c.peak_regs <= 48);
        verify_program(&puzzle, &c.program).unwrap();
    }

    let mut ws = LnsWorkspace::default();
    let cfg = MemeticConfig {
        lns_time_secs: 0.12,
        recombine_time_secs: 0.0,
        ..MemeticConfig::default()
    };
    let mem = run_memetic(&puzzle, &[cand], &[], None, &cfg, &mut ws);
    assert!(mem.best.peak_regs <= MAX_REGS as u8);
    verify_program(&puzzle, &mem.best.program).unwrap();
}

#[test]
fn elite_archive_capacity_jaccard_cone_protection_and_snapshot_isolation() {
    let puzzle = Puzzle {
        id: "arch_test".to_owned(),
        starting_values: vec![3, 5, 7],
        targets: vec![24, 38],
        value_limit: 1_000,
        registers: 48,
    };
    let mut archive = EliteArchive::new(&puzzle, 4, 0.75);

    // 1. Global best (5 ops): cone(24)=3, cone(38)=2.
    let cand_best = build_cand_from_steps(
        &puzzle,
        &[
            (Op::Add, 3, 5, 8),
            (Op::Add, 8, 8, 16),
            (Op::Add, 16, 8, 24),
            (Op::Mul, 5, 7, 35),
            (Op::Add, 35, 3, 38),
        ],
        "best",
    );
    assert!(archive.insert(cand_best.clone()));
    assert!(!archive.insert(cand_best));

    // 2. Sole champion on cone(24)=2 (8 ops total: disjoint long 38 route).
    let cand_champ24 = build_cand_from_steps(
        &puzzle,
        &[
            (Op::Add, 3, 5, 8),
            (Op::Mul, 3, 8, 24),
            (Op::Mul, 5, 5, 25),
            (Op::Sub, 25, 3, 22),
            (Op::Add, 22, 7, 29),
            (Op::Add, 29, 5, 34),
            (Op::Add, 34, 7, 41),
            (Op::Sub, 41, 3, 38),
        ],
        "champ24",
    );
    assert!(archive.insert(cand_champ24));

    // 3. Mid A (6 ops): cone(24)=3, cone(38)=3.
    let cand_mid_a = build_cand_from_steps(
        &puzzle,
        &[
            (Op::Add, 3, 7, 10),
            (Op::Add, 10, 7, 17),
            (Op::Add, 17, 7, 24),
            (Op::Mul, 3, 7, 21),
            (Op::Add, 21, 10, 31),
            (Op::Add, 31, 7, 38),
        ],
        "mid_a",
    );
    assert!(archive.insert(cand_mid_a));

    // 4. Mid B (7 ops): cone(24)=3, cone(38)=4 (unprotected worst unprotected candidate).
    let cand_mid_b = build_cand_from_steps(
        &puzzle,
        &[
            (Op::Add, 5, 7, 12),
            (Op::Add, 12, 5, 17),
            (Op::Add, 17, 7, 24),
            (Op::Mul, 3, 5, 15),
            (Op::Add, 15, 5, 20),
            (Op::Add, 20, 3, 23),
            (Op::Add, 23, 15, 38),
        ],
        "mid_b",
    );
    assert!(archive.insert(cand_mid_b));
    assert_eq!(archive.len(), 4);

    // High-Jaccard variant of `champ24` (9 ops, 8/9 values shared -> Jaccard 0.889 >= 0.75) rejected.
    let cand_high_jacc = build_cand_from_steps(
        &puzzle,
        &[
            (Op::Add, 3, 5, 8),
            (Op::Mul, 3, 8, 24),
            (Op::Mul, 5, 5, 25),
            (Op::Sub, 25, 3, 22),
            (Op::Add, 22, 7, 29),
            (Op::Add, 29, 5, 34),
            (Op::Add, 34, 7, 41),
            (Op::Add, 41, 5, 46),
            (Op::Sub, 46, 8, 38),
        ],
        "high_jacc",
    );
    assert!(!archive.insert(cand_high_jacc));

    // Snapshot isolation before novel insertion.
    let snap = archive.snapshot();
    let snap_gen = snap.generation;
    let snap_count = snap.entries.len();

    // Novel candidate (6 ops, low Jaccard < 0.75) admits and evicts unprotected `mid_b` while
    // retaining both global best (`best`) and sole cone champion (`champ24`).
    let cand_novel = build_cand_from_steps(
        &puzzle,
        &[
            (Op::Mul, 7, 7, 49),
            (Op::Mul, 5, 5, 25),
            (Op::Sub, 49, 25, 24),
            (Op::Sub, 49, 7, 42),
            (Op::Add, 42, 3, 45),
            (Op::Sub, 45, 7, 38),
        ],
        "novel",
    );
    assert!(archive.insert(cand_novel));
    assert_eq!(archive.len(), 4);
    assert!(
        archive
            .entries()
            .iter()
            .any(|e| e.cand.provenance == "best")
    );
    assert!(
        archive
            .entries()
            .iter()
            .any(|e| e.cand.provenance == "champ24")
    );
    assert!(
        archive
            .entries()
            .iter()
            .any(|e| e.cand.provenance == "novel")
    );

    assert_eq!(snap.generation, snap_gen);
    assert_eq!(snap.entries.len(), snap_count);
    assert!(!snap.entries.iter().any(|e| e.cand.provenance == "novel"));
}

#[test]
fn prune_and_squeeze_and_joint_cone_cut_drop_ops_on_distinct_redundant_dags() {
    // Targets [110, 141] from [10, 11, 20, 31]:
    // 110 = 10 * 11 (shared root product), 130 = 110 + 20 (single-use parent), 141 = 130 + 11.
    // Neither 130 nor 141 is Root op Root, so `canonicalize` preserves 3 ops, whereas optimal
    // takes 2 ops: 110 = 10 * 11 and 141 = 110 + 31 (eliminating single-use 130).
    let puzzle = Puzzle {
        id: "lns_prune_cone".to_owned(),
        starting_values: vec![10, 11, 20, 31],
        targets: vec![110, 141],
        value_limit: 10_000,
        registers: 48,
    };
    let cand = build_cand_from_steps(
        &puzzle,
        &[
            (Op::Mul, 10, 11, 110),
            (Op::Add, 110, 20, 130),
            (Op::Add, 130, 11, 141),
        ],
        "subopt_3",
    );
    assert_eq!(cand.program.len(), 3);

    let pruned = prune_and_squeeze(&puzzle, &cand.dag);
    let p_cand = pruned
        .candidate
        .expect("prune_and_squeeze eliminates single-use 130");
    assert_eq!(p_cand.program.len(), 2);
    verify_program(&puzzle, &p_cand.program).unwrap();

    let mut ws = LnsWorkspace::default();
    let mut best_cone_len = cand.program.len();
    for seed in 1u64..=16 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let cone_out = joint_cone_cut(&puzzle, &cand.dag, &mut rng, &mut ws);
        if let Some(c) = cone_out.candidate {
            verify_program(&puzzle, &c.program).unwrap();
            best_cone_len = best_cone_len.min(c.program.len());
        }
    }
    assert_eq!(best_cone_len, 2);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn all_five_lns_operators_preserve_legality_and_acyclicity(
        raw_starts in prop::collection::vec(2u64..45, 3..=5),
        ops_pattern in prop::collection::vec((0u8..4, 0usize..12, 0usize..12), 4..=8),
        seed in any::<u64>(),
    ) {
        let mut starts = raw_starts;
        starts.sort_unstable();
        starts.dedup();
        if starts.len() < 2 {
            starts.push(starts[0] + 7);
        }

        let value_limit = 5_000u64;
        let mut pool = starts.clone();
        let mut gen_steps: Vec<(Op, u64, u64, u64)> = Vec::new();
        for &(op_idx, ai, bi) in &ops_pattern {
            let a = pool[ai % pool.len()];
            let b = pool[bi % pool.len()];
            let op = match op_idx {
                0 => Op::Add,
                1 => Op::Sub,
                2 => Op::Mul,
                _ => Op::Div,
            };
            if let Some(val) = checked_apply(op, a, b, value_limit)
                && !pool.contains(&val)
            {
                pool.push(val);
                gen_steps.push((op, a, b, val));
            }
        }
        let targets: Vec<u64> = if pool.len() > starts.len() {
            pool[starts.len()..].iter().copied().take(4).collect()
        } else {
            let fallback = starts[0] + starts[1];
            gen_steps.push((Op::Add, starts[0], starts[1], fallback));
            vec![fallback]
        };
        let puzzle = Puzzle {
            id: format!("prop_{seed}"),
            starting_values: starts,
            targets,
            value_limit,
            registers: 48,
        };

        let init = build_cand_from_steps(&puzzle, &gen_steps, "prop_init");

        let mut lws = LnsWorkspace::default();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let moves = [
            joint_cone_cut(&puzzle, &init.dag, &mut rng, &mut lws),
            hub_perturb(&puzzle, &init.dag, None, &mut rng, &mut lws),
            window_order_beam(&puzzle, &init.dag, &mut rng, &mut lws),
            egraph_rewrite(&puzzle, &init.dag, &mut rng),
            prune_and_squeeze(&puzzle, &init.dag),
            run_single_operator(&puzzle, &init, LnsOpKind::JointConeCut, None, &mut rng, &mut lws),
        ];

        for mv in moves {
            if let Some(cand) = mv.candidate {
                prop_assert!(cand.peak_regs <= MAX_REGS as u8);
                prop_assert!(cand.program.len() <= MAX_INSTRUCTIONS);
                verify_dag(&puzzle, &cand.dag).expect("valid DAG");
                verify_program(&puzzle, &cand.program).expect("valid program");
            }
        }

        let mem = run_memetic(
            &puzzle,
            std::slice::from_ref(&init),
            &[],
            None,
            &MemeticConfig {
                lns_time_secs: 0.05,
                recombine_time_secs: 0.05,
                seed,
                ..MemeticConfig::default()
            },
            &mut lws,
        );
        prop_assert!(mem.best.peak_regs <= MAX_REGS as u8);
        prop_assert!(mem.best.program.len() <= init.program.len());
        verify_dag(&puzzle, &mem.best.dag).expect("memetic valid DAG");
        verify_program(&puzzle, &mem.best.program).expect("memetic valid program");
    }
}

#[test]
fn lns_uphill_egraph_intermediate_zeroing_and_archive_invariants() {
    // 1. E-graph: commutative orig_edges canonicalization, novel equal intermediate merging,
    // and zero marginal cost for emitted intermediates.
    let puzzle_eg = Puzzle {
        id: "eg_pr4".to_owned(),
        starting_values: vec![3, 5, 7],
        targets: vec![31, 120],
        value_limit: 500,
        registers: 48,
    };
    let (mut dag_eg, map_eg) = ValueDag::with_roots(&puzzle_eg);
    // Target 120 via (3 + 5) * 3 * 5 -> 8, 24_a, 120.
    // Target 31 via ((5 * 3) + (3 * 3)) + 7 -> 15, 9, 24_b, 31 (two distinct trees yielding 24!).
    let n8 = dag_eg.push_op(8, Op::Add, map_eg[&5], map_eg[&3]);
    let n24_a = dag_eg.push_op(24, Op::Mul, n8, map_eg[&3]);
    let _t120 = dag_eg.push_op(120, Op::Mul, n24_a, map_eg[&5]);
    let n15 = dag_eg.push_op(15, Op::Mul, map_eg[&5], map_eg[&3]);
    let n9 = dag_eg.push_op(9, Op::Mul, map_eg[&3], map_eg[&3]);
    let n24_b = dag_eg.push_op(24, Op::Add, n15, n9);
    let _t31 = dag_eg.push_op(31, Op::Add, n24_b, map_eg[&7]);
    dag_eg.recompute_hashes();
    let eg_out = rewrite_subdag_egraph(&puzzle_eg, &dag_eg, &puzzle_eg.targets, true);
    let eg_cand = eg_out
        .candidate
        .expect("egraph merges novel intermediate 24");
    assert!(eg_cand.program.len() <= 4);
    assert!(
        !eg_out
            .bridges
            .iter()
            .any(|b| b.op == Op::Add && b.left_val == 3 && b.right_val == 5 && b.result_val == 8),
        "canonicalized commutative orig_edges must not re-emit 3+5=8 as bridge"
    );

    // 2. Uphill allowance gating (`allow_uphill = true` permits +1 step while `false` rejects).
    let puzzle_up = Puzzle {
        id: "uphill_gate".to_owned(),
        starting_values: vec![3, 5, 11, 17],
        targets: vec![60, 66],
        value_limit: 500,
        registers: 48,
    };
    let cand_up = build_cand_from_steps(
        &puzzle_up,
        &[
            (Op::Mul, 5, 11, 55),
            (Op::Add, 55, 5, 60),
            (Op::Add, 55, 11, 66),
        ],
        "up_init",
    );
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut ws = LnsWorkspace::default();
    let no_up = window_order_beam_with(&puzzle_up, &cand_up.dag, &mut rng, &mut ws, false);
    let yes_up = window_order_beam_with(&puzzle_up, &cand_up.dag, &mut rng, &mut ws, true);
    let c_yes = yes_up
        .candidate
        .expect("allow_uphill=true should allow 4-op window rebuild when MITM misses 55");
    assert_eq!(c_yes.program.len(), cand_up.program.len() + 1);
    assert!(
        no_up.candidate.is_none(),
        "allow_uphill=false must reject +1 op proposal"
    );
    let eg_no_up = rewrite_subdag_egraph_with(&puzzle_up, &cand_up.dag, &[], false, false);
    if let Some(c) = eg_no_up.candidate {
        assert!(c.program.len() <= cand_up.program.len());
    }

    // 3. EliteArchive: quality ceiling, no generation bump on immediate eviction, and empty-DAG cone cost.
    let empty_dag = ValueDag::new();
    let empty_cones = compute_cone_costs(&puzzle_up.targets, &empty_dag);
    assert_eq!(empty_cones, vec![u16::MAX, u16::MAX]);

    let p_arch = Puzzle {
        id: "arch_pr4".to_owned(),
        starting_values: vec![2],
        targets: vec![32],
        value_limit: 1_000,
        registers: 48,
    };
    let best_arch = build_cand_from_steps(
        &p_arch,
        &[
            (Op::Mul, 2, 2, 4),
            (Op::Mul, 4, 2, 8),
            (Op::Mul, 8, 2, 16),
            (Op::Mul, 16, 2, 32),
        ],
        "best",
    );
    let mut worse_steps = vec![(Op::Add, 2, 2, 4)];
    let mut acc = 4u64;
    for _ in 0..14 {
        worse_steps.push((Op::Add, acc, 2, acc + 2));
        acc += 2;
    }
    let very_worse = build_cand_from_steps(&p_arch, &worse_steps, "worse");
    assert_eq!(very_worse.program.len(), 15);

    let mut arch = EliteArchive::new(&p_arch, 4, 0.99);
    assert!(arch.insert(best_arch));
    let c5 = build_cand_from_steps(
        &p_arch,
        &[
            (Op::Add, 2, 2, 4),
            (Op::Add, 4, 2, 6),
            (Op::Add, 6, 2, 8),
            (Op::Mul, 8, 2, 16),
            (Op::Mul, 16, 2, 32),
        ],
        "c5",
    );
    let c6 = build_cand_from_steps(
        &p_arch,
        &[
            (Op::Add, 2, 2, 4),
            (Op::Add, 4, 2, 6),
            (Op::Add, 6, 2, 8),
            (Op::Add, 8, 2, 10),
            (Op::Add, 10, 6, 16),
            (Op::Mul, 16, 2, 32),
        ],
        "c6",
    );
    let c7 = build_cand_from_steps(
        &p_arch,
        &[
            (Op::Add, 2, 2, 4),
            (Op::Add, 4, 2, 6),
            (Op::Add, 6, 2, 8),
            (Op::Add, 8, 2, 10),
            (Op::Add, 10, 2, 12),
            (Op::Add, 12, 4, 16),
            (Op::Mul, 16, 2, 32),
        ],
        "c7",
    );
    let c8 = build_cand_from_steps(
        &p_arch,
        &[
            (Op::Add, 2, 2, 4),
            (Op::Add, 4, 2, 6),
            (Op::Add, 6, 2, 8),
            (Op::Add, 8, 2, 10),
            (Op::Add, 10, 2, 12),
            (Op::Add, 12, 2, 14),
            (Op::Add, 14, 2, 16),
            (Op::Mul, 16, 2, 32),
        ],
        "c8",
    );
    assert!(arch.insert(c5));
    assert!(arch.insert(c6));
    assert!(arch.insert(c7));
    let gen_full = arch.generation();
    assert!(
        !arch.insert(very_worse),
        "candidate exceeding quality ceiling (15 > 4 + 1 + 8) must be rejected once archive is full"
    );
    assert_eq!(arch.generation(), gen_full);

    // Within quality ceiling (8 <= 13), but worst non-protected entry -> immediately evicted,
    // returning false without advancing generation.
    assert!(
        !arch.insert(c8),
        "immediately evicted elite must return false and not advance generation"
    );
    assert_eq!(arch.generation(), gen_full);
}
