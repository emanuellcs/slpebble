//! Integration tests for `slpebble-store` WAL persistence, rkyv+zstd codecs, and CSV export.

use slpebble_core::{
    CandidateDag, DesignTier, Family, Instruction, LinearProgram, Op, PracticePuzzle, Puzzle, Reg,
    lift_program_to_dag,
};
use slpebble_store::{HypergraphBridge, Store, decode_dag, encode_dag};
use tempfile::TempDir;

#[test]
fn wal_bkp_promotion_codec_and_export_round_trip() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("test.db");
    let mut store = Store::open(&db_path).unwrap();

    let puzzle = Puzzle {
        id: "example_0001".to_owned(),
        starting_values: vec![3],
        targets: vec![1, 2, 5, 8],
        value_limit: 9,
        registers: 48,
    };
    store.upsert_puzzle(&puzzle, 4).unwrap();

    // Worse 5-instruction solution first.
    let reg = |i| Reg::new(i).unwrap();
    let worse_prog = LinearProgram::new(vec![
        Instruction::new(Op::Div, reg(0), reg(0), reg(1)),
        Instruction::new(Op::Sub, reg(0), reg(1), reg(2)),
        Instruction::new(Op::Add, reg(0), reg(2), reg(3)),
        Instruction::new(Op::Add, reg(0), reg(3), reg(4)),
        Instruction::new(Op::Add, reg(1), reg(1), reg(5)),
    ]);
    let worse_dag = lift_program_to_dag(&puzzle, &worse_prog).unwrap();
    let worse_cand = CandidateDag {
        dag: worse_dag.clone(),
        program: worse_prog,
        peak_regs: 6,
        provenance: "worse".to_owned(),
        discovery_cost_sec: 0.0,
    };
    assert!(store.promote_bkp(&puzzle, &worse_cand).unwrap());

    // Optimal 4-instruction solution replaces it.
    let best_prog =
        LinearProgram::from_json_str(r#"[["/",0,0,1],["-",0,1,2],["+",0,2,3],["+",0,3,4]]"#)
            .unwrap();
    let mut best_dag = lift_program_to_dag(&puzzle, &best_prog).unwrap();
    best_dag.canonicalize(&puzzle).unwrap();
    let blob = encode_dag(&best_dag).unwrap();
    let decoded = decode_dag(&blob).unwrap();
    assert_eq!(best_dag, decoded);

    let best_cand = CandidateDag {
        dag: best_dag,
        program: best_prog,
        peak_regs: 5,
        provenance: "best".to_owned(),
        discovery_cost_sec: 0.0,
    };
    assert!(store.promote_bkp(&puzzle, &best_cand).unwrap());
    // Re-submitting worse must NOT overwrite.
    assert!(!store.promote_bkp(&puzzle, &worse_cand).unwrap());

    assert!(store.insert_elite(&puzzle.id, &best_cand, None).unwrap());
    // Duplicate edge_hash ignored cleanly.
    assert!(!store.insert_elite(&puzzle.id, &best_cand, None).unwrap());

    let stats = store.stats(Some(false)).unwrap();
    assert_eq!(stats.puzzle_count, 1);
    assert_eq!(stats.solved_count, 1);
    assert_eq!(stats.total_ops, 4);

    let out_csv = dir.path().join("sub.csv");
    let exp = store.export_submission_csv(&out_csv, false).unwrap();
    assert_eq!(exp.rows, 1);
    assert_eq!(exp.total_ops, 4);

    let loaded = slpebble_core::load_submission_csv(&out_csv).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].0, "example_0001");
    assert_eq!(loaded[0].1.len(), 4);

    let puzzles = store.load_puzzles(Some(false)).unwrap();
    assert_eq!(puzzles.len(), 1);
    assert_eq!(puzzles[0].0.id, "example_0001");
    assert_eq!(puzzles[0].1, 4);

    let elites = store.load_elites(&puzzle.id, 10).unwrap();
    assert_eq!(elites.len(), 1);
    assert_eq!(elites[0].op_count, 4);
    assert_eq!(elites[0].provenance, "best");

    let bridges = vec![HypergraphBridge {
        op: Op::Add,
        left_val: 1,
        right_val: 2,
        result_val: 3,
        provenance: "test_bridge".to_owned(),
    }];
    assert_eq!(store.insert_bridges(&puzzle.id, &bridges).unwrap(), 1);
    assert_eq!(store.insert_bridges(&puzzle.id, &bridges).unwrap(), 0);
    let loaded_bridges = store.load_bridges(&puzzle.id).unwrap();
    assert_eq!(loaded_bridges, bridges);

    let pp = PracticePuzzle {
        puzzle: Puzzle {
            id: "practice_0001".to_owned(),
            starting_values: vec![2],
            targets: vec![4],
            value_limit: 100,
            registers: 48,
        },
        family: Family::Tiny,
        design_tier: DesignTier::Easy,
        lower_bound: 1,
    };
    store.upsert_practice_puzzle(&pp).unwrap();
    let loaded_pp = store.load_practice_puzzles().unwrap();
    assert_eq!(loaded_pp, vec![pp]);
}
