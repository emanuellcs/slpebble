//! Integration tests for `slpebble-store` WAL persistence, rkyv+zstd codecs, and CSV export.

use slpebble_core::{
    CandidateDag, DesignTier, Family, Instruction, LinearProgram, Op, PracticePuzzle, Puzzle, Reg,
    lift_program_to_dag,
};
use slpebble_store::{BanditArmRow, HypergraphBridge, Store, decode_dag, encode_dag};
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

    let bandit_rows = vec![BanditArmRow {
        puzzle_id: puzzle.id.clone(),
        arm: "lns_cone".to_owned(),
        alpha: 1.5,
        beta: 2.25,
        alpha_floor: 0.2,
        beta_0: 1.0,
        freshness: 0.75,
        last_spent_quanta: 3.5,
        operator_version: 1,
    }];
    assert_eq!(store.upsert_bandit_stats(&bandit_rows).unwrap(), 1);
    let loaded_bandit = store.load_bandit_stats(Some(false)).unwrap();
    assert_eq!(loaded_bandit, bandit_rows);

    assert_eq!(
        store
            .update_puzzle_bounds(&[(puzzle.id.clone(), 3, 4.2, Some("{\"n\":4}".to_owned()))])
            .unwrap(),
        1
    );
    let bounds = store.load_puzzle_bounds(Some(false)).unwrap();
    // hard_lb must remain monotonic MAX(4, 3) == 4.
    assert_eq!(bounds, vec![(puzzle.id.clone(), 4, Some(4.2))]);

    assert_eq!(
        store.count_elites(Some(false)).unwrap(),
        vec![(puzzle.id.clone(), 1)]
    );
    assert_eq!(
        store.count_bridges(Some(false)).unwrap(),
        vec![(puzzle.id.clone(), 1)]
    );
    assert_eq!(
        store.load_bkp_op_counts(Some(false)).unwrap(),
        vec![(puzzle.id.clone(), 4, 5, "best".to_owned())]
    );
    assert_eq!(store.integrity_check().unwrap(), "ok");
    store.checkpoint_wal().unwrap();
}

#[test]
fn elite_conflict_update_pruning_and_schema_migration() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("mig.db");

    // Simulate a legacy user_version = 0 DB with the old 2-column index.
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        conn.execute_batch(
            "CREATE TABLE puzzles (
                id TEXT PRIMARY KEY,
                is_practice INTEGER NOT NULL,
                family TEXT,
                design_tier TEXT,
                starting_values_json TEXT NOT NULL,
                targets_json TEXT NOT NULL,
                value_limit INTEGER NOT NULL,
                registers INTEGER NOT NULL,
                hard_lb INTEGER NOT NULL,
                ach_floor REAL,
                fingerprint_json TEXT
            );
            CREATE TABLE bkp (
                puzzle_id TEXT PRIMARY KEY REFERENCES puzzles(id),
                program_json TEXT NOT NULL,
                op_count INTEGER NOT NULL,
                cell_bytes INTEGER NOT NULL,
                peak_regs INTEGER NOT NULL,
                bit_sum INTEGER NOT NULL,
                provenance TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            );
            CREATE TABLE elite_archive (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                puzzle_id TEXT NOT NULL REFERENCES puzzles(id),
                edge_hash INTEGER NOT NULL,
                value_hash INTEGER NOT NULL,
                op_count INTEGER NOT NULL,
                peak_regs INTEGER NOT NULL,
                bit_sum INTEGER NOT NULL,
                provenance TEXT NOT NULL,
                dag_rkyv_zstd BLOB NOT NULL,
                cone_costs_json TEXT,
                created_at INTEGER NOT NULL,
                UNIQUE(puzzle_id, edge_hash)
            );
            CREATE INDEX idx_elite_puzzle ON elite_archive(puzzle_id, op_count);",
        )
        .unwrap();
    }

    let mut store = Store::open(&db_path).unwrap();
    let uv: i64 = store
        .connection()
        .pragma_query_value(None, "user_version", |r| r.get(0))
        .unwrap();
    assert_eq!(uv, 1);

    let idx_sql: String = store
        .connection()
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name='idx_elite_puzzle'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(idx_sql.contains("peak_regs") && idx_sql.contains("bit_sum"));

    let puzzle = Puzzle {
        id: "scored_0001".to_owned(),
        starting_values: vec![3],
        targets: vec![1, 2, 5, 8],
        value_limit: 9,
        registers: 48,
    };
    store.upsert_puzzle(&puzzle, 4).unwrap();
    let prog = LinearProgram::from_json_str(r#"[["/",0,0,1],["-",0,1,2],["+",0,2,3],["+",0,3,4]]"#)
        .unwrap();
    let mut dag = lift_program_to_dag(&puzzle, &prog).unwrap();
    dag.canonicalize(&puzzle).unwrap();

    let high_peak = CandidateDag {
        dag: dag.clone(),
        program: prog.clone(),
        peak_regs: 12,
        provenance: "hi".to_owned(),
        discovery_cost_sec: 0.0,
    };
    assert!(store.promote_bkp(&puzzle, &high_peak).unwrap());
    assert!(store.insert_elite(&puzzle.id, &high_peak, None).unwrap());

    // Same edge_hash with strictly lower peak_regs must update via ON CONFLICT DO UPDATE.
    let low_peak = CandidateDag {
        dag: dag.clone(),
        program: prog.clone(),
        peak_regs: 4,
        provenance: "lo".to_owned(),
        discovery_cost_sec: 0.0,
    };
    assert!(store.insert_elite(&puzzle.id, &low_peak, None).unwrap());
    assert!(!store.insert_elite(&puzzle.id, &high_peak, None).unwrap());
    let loaded = store.load_elites(&puzzle.id, 10).unwrap();
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].peak_regs, 4);
    assert_eq!(loaded[0].provenance, "lo");

    // Insert a second elite exceeding the ratio ceiling and verify prune_elites drops it.
    let mut bloated_dag = dag;
    let r0 = slpebble_core::NodeId(0);
    for _ in 0..10 {
        bloated_dag.push_op(6, Op::Add, r0, r0);
    }
    bloated_dag.recompute_hashes();
    let bloated = CandidateDag {
        dag: bloated_dag,
        program: prog,
        peak_regs: 5,
        provenance: "bloated".to_owned(),
        discovery_cost_sec: 0.0,
    };
    assert!(store.insert_elite(&puzzle.id, &bloated, None).unwrap());
    assert_eq!(
        store.prune_elites(Some(&puzzle.id), 10, 1.25, 2).unwrap(),
        1
    );
    assert_eq!(store.load_elites(&puzzle.id, 10).unwrap().len(), 1);

    let bridges = vec![
        HypergraphBridge {
            op: Op::Add,
            left_val: 1,
            right_val: 2,
            result_val: 3,
            provenance: "b1".to_owned(),
        },
        HypergraphBridge {
            op: Op::Add,
            left_val: 2,
            right_val: 3,
            result_val: 5,
            provenance: "b2".to_owned(),
        },
    ];
    assert_eq!(store.insert_bridges(&puzzle.id, &bridges).unwrap(), 2);
    assert_eq!(store.prune_bridges(1).unwrap(), 1);
    assert_eq!(store.load_bridges(&puzzle.id).unwrap()[0].result_val, 5);

    let ro = Store::open_readonly(&db_path).unwrap();
    let ro_stats = ro.stats(Some(false)).unwrap();
    assert_eq!(ro_stats.total_ops, 4);
    let ro_csv = dir.path().join("ro_export.csv");
    assert_eq!(ro.export_submission_csv(&ro_csv, false).unwrap().rows, 1);
    assert!(ro_csv.exists());
}
