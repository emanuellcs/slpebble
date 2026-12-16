//! Layer 4 CLI orchestrator, floor calibrator, and 3-queue Thompson Sampling campaign driver.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use hashbrown::HashMap;
use slpebble_core::{
    CandidateDag, LinearProgram, Puzzle, lift_program_to_dag, load_practice_puzzles_csv,
    load_puzzles_csv, load_submission_csv, verify_program,
};
use slpebble_pebble::{PebbleResult, canonicalize_pebble_safe, schedule_tier1a};
use slpebble_store::Store;

/// Touches workspace crate links during Milestone 1 skeleton integration.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = (
        slpebble_core::MAX_REGS,
        slpebble_pebble::PebbleResult::is_feasible,
        slpebble_num::core_layer(),
        slpebble_mitm_cpu::core_layer(),
        slpebble_mitm_gpu::cuda_compiled(),
        slpebble_construct::core_layer(),
        slpebble_cpsat::ortools_enabled(),
        slpebble_lns::core_layer(),
    );
    0
}

/// Summary of lifting and canonicalizing a baseline submission CSV into the BKP store.
#[derive(Clone, Copy, Debug)]
pub struct LiftSummary {
    /// Total scored puzzles processed.
    pub puzzles: usize,
    /// Raw baseline instruction sum before lifting.
    pub raw_total_ops: usize,
    /// Resulting stored BKP instruction sum after guarded canonicalization + Tier 1A pebbling.
    pub lifted_total_ops: usize,
    /// Number of puzzles whose instruction count strictly dropped via canonicalization.
    pub improved_puzzles: usize,
    /// Number of canonicalized DAGs scheduled by Tier 1A vs raw baseline fallback.
    pub tier1a_feasible: usize,
    /// Elapsed wall-clock seconds.
    pub elapsed_sec: f64,
}

/// Lifts a valid baseline submission (such as `sample_submission.csv`) into `db_path`.
pub fn lift_baseline_into_store(
    puzzles_csv: &Path,
    practice_csv: Option<&Path>,
    sample_csv: &Path,
    db_path: &Path,
) -> Result<LiftSummary> {
    let start = Instant::now();
    let puzzles = load_puzzles_csv(puzzles_csv)
        .with_context(|| format!("load puzzles {}", puzzles_csv.display()))?;
    let sample_rows = load_submission_csv(sample_csv)
        .with_context(|| format!("load sample submission {}", sample_csv.display()))?;

    let mut store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;

    if let Some(p_path) = practice_csv {
        let practice = load_practice_puzzles_csv(p_path)
            .with_context(|| format!("load practice {}", p_path.display()))?;
        for pp in &practice {
            store.upsert_practice_puzzle(pp)?;
        }
    }

    let mut by_id: HashMap<String, Puzzle> = HashMap::with_capacity(puzzles.len());
    for p in puzzles {
        store.upsert_puzzle(&p, p.trivial_lower_bound())?;
        by_id.insert(p.id.clone(), p);
    }

    let mut raw_total_ops = 0usize;
    let mut lifted_total_ops = 0usize;
    let mut improved_puzzles = 0usize;
    let mut tier1a_feasible = 0usize;

    for (id, raw_prog) in sample_rows {
        let puzzle = by_id
            .get(&id)
            .with_context(|| format!("sample row references unknown puzzle {id}"))?;
        let raw_stats =
            verify_program(puzzle, &raw_prog).with_context(|| format!("verify baseline {id}"))?;
        raw_total_ops += raw_prog.len();

        let mut dag = lift_program_to_dag(puzzle, &raw_prog)
            .with_context(|| format!("lift baseline {id}"))?;

        let raw_cand = CandidateDag {
            dag: dag.clone(),
            program: raw_prog.clone(),
            peak_regs: raw_stats.max_defined_regs,
            provenance: "sample_baseline".to_owned(),
            discovery_cost_sec: 0.0,
        };
        let _ = store.promote_bkp(puzzle, &raw_cand)?;

        let pebble_res = match canonicalize_pebble_safe(puzzle, &mut dag) {
            Ok(res) => res,
            Err(_) => schedule_tier1a(puzzle, &dag)?,
        };

        let mut final_ops = raw_prog.len();
        if let PebbleResult::Feasible { program, peak_regs } = pebble_res {
            tier1a_feasible += 1;
            let cand = CandidateDag {
                dag,
                program,
                peak_regs,
                provenance: "m1_lift_canonical".to_owned(),
                discovery_cost_sec: 0.0,
            };
            if cand.program.len() < final_ops {
                improved_puzzles += 1;
                final_ops = cand.program.len();
            }
            let _ = store.promote_bkp(puzzle, &cand)?;
            let _ = store.insert_elite(puzzle.id.as_str(), &cand, None);
        } else {
            let _ = store.insert_elite(puzzle.id.as_str(), &raw_cand, None);
        }

        // Compare against stored BKP in case a prior run already held a shorter program.
        if let Some((stored_prog, _)) = store.load_bkp(&puzzle.id)? {
            lifted_total_ops += stored_prog.len().min(final_ops);
        } else {
            lifted_total_ops += final_ops;
        }
    }

    let _ = LinearProgram::default();
    Ok(LiftSummary {
        puzzles: by_id.len(),
        raw_total_ops,
        lifted_total_ops,
        improved_puzzles,
        tier1a_feasible,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}
