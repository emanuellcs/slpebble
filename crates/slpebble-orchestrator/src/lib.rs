//! Layer 4 CLI orchestrator, floor calibrator, and 3-queue Thompson Sampling campaign driver.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result};
use hashbrown::HashMap;
use rayon::prelude::*;
use slpebble_construct::{
    ConstructConfig, ConstructOutput, ConstructWorkspace, build_baseline_candidate,
    construct_portfolio_with,
};
use slpebble_core::{
    CandidateDag, DesignTier, Family, LinearProgram, Puzzle, lift_program_to_dag,
    load_practice_puzzles_csv, load_puzzles_csv, load_submission_csv, verify_program,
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

/// Aggregated statistics for one `(Family, DesignTier)` slice on `practice_puzzles.csv`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PracticeCellStats {
    pub count: usize,
    pub hard_lb_sum: usize,
    pub baseline_ops_sum: usize,
    pub construct_ops_sum: usize,
    pub max_peak_regs: u8,
    pub certified_optimal_count: usize,
}

/// Summary emitted by [`benchmark_practice`] across all 200 labeled practice puzzles.
#[derive(Clone, Debug)]
pub struct PracticeBenchSummary {
    pub total_puzzles: usize,
    pub total_hard_lb: usize,
    pub baseline_total_ops: usize,
    pub construct_total_ops: usize,
    pub tiny_total: usize,
    pub tiny_certified_optimal: usize,
    pub by_family_tier: BTreeMap<(&'static str, &'static str), PracticeCellStats>,
    pub elapsed_sec: f64,
}

/// Summary emitted by [`construct_scored_into_store`].
#[derive(Clone, Copy, Debug)]
pub struct ConstructRunSummary {
    pub puzzles: usize,
    pub newly_promoted: usize,
    pub certified_tiny: usize,
    pub construct_portfolio_sum: usize,
    pub store_total_ops: usize,
    pub max_peak_regs: u8,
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

/// Evaluates both the deterministic binary baseline and Layer 1 Solvers A-E across all 200
/// labeled rows in `practice_puzzles.csv`, returning a 5-family x 3-tier breakdown.
pub fn benchmark_practice(
    practice_csv: &Path,
    db_path: Option<&Path>,
) -> Result<PracticeBenchSummary> {
    let start = Instant::now();
    let practice = load_practice_puzzles_csv(practice_csv)
        .with_context(|| format!("load practice {}", practice_csv.display()))?;

    let cfg = ConstructConfig::default();
    let done_cnt = AtomicUsize::new(0);
    let total_cnt = practice.len();
    let outcomes: Vec<(CandidateDag, ConstructOutput)> = practice
        .par_iter()
        .map_init(ConstructWorkspace::default, |ws, pp| {
            let base = build_baseline_candidate(&pp.puzzle)
                .expect("deterministic binary baseline always constructs valid program");
            let out = construct_portfolio_with(&pp.puzzle, None, &cfg, ws);
            let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
            if done.is_multiple_of(50) || done == total_cnt {
                eprintln!("[bench-practice] progress {done}/{total_cnt}");
            }
            (base, out)
        })
        .collect();

    let mut store = match db_path {
        Some(path) => Some(Store::open(path)?),
        None => None,
    };

    let mut total_hard_lb = 0usize;
    let mut baseline_total_ops = 0usize;
    let mut construct_total_ops = 0usize;
    let mut tiny_total = 0usize;
    let mut tiny_certified_optimal = 0usize;
    let mut by_family_tier: BTreeMap<(&'static str, &'static str), PracticeCellStats> =
        BTreeMap::new();

    for (pp, (base, out)) in practice.iter().zip(outcomes.iter()) {
        let best = out
            .candidates
            .first()
            .with_context(|| format!("no valid candidate for practice {}", pp.puzzle.id))?;
        verify_program(&pp.puzzle, &base.program)?;
        verify_program(&pp.puzzle, &best.program)?;

        if pp.family == Family::Tiny {
            tiny_total += 1;
            if out.certified_optimal {
                tiny_certified_optimal += 1;
            }
        }

        total_hard_lb += pp.lower_bound;
        baseline_total_ops += base.program.len();
        construct_total_ops += best.program.len();

        let cell = by_family_tier
            .entry((pp.family.as_str(), pp.design_tier.as_str()))
            .or_default();
        cell.count += 1;
        cell.hard_lb_sum += pp.lower_bound;
        cell.baseline_ops_sum += base.program.len();
        cell.construct_ops_sum += best.program.len();
        cell.max_peak_regs = cell.max_peak_regs.max(best.peak_regs);
        if out.certified_optimal {
            cell.certified_optimal_count += 1;
        }

        if let Some(st) = store.as_mut() {
            st.upsert_practice_puzzle(pp)?;
            let _ = st.promote_bkp(&pp.puzzle, base)?;
            let _ = st.promote_bkp(&pp.puzzle, best)?;
            for cand in out.candidates.iter().take(3) {
                let _ = st.insert_elite(&pp.puzzle.id, cand, None);
            }
        }
    }

    let _ = (DesignTier::Easy, Family::Tiny);
    Ok(PracticeBenchSummary {
        total_puzzles: practice.len(),
        total_hard_lb,
        baseline_total_ops,
        construct_total_ops,
        tiny_total,
        tiny_certified_optimal,
        by_family_tier,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}

/// Runs Layer 1 constructors across all scored puzzles in parallel, promoting improvements to SQLite.
pub fn construct_scored_into_store(
    puzzles_csv: &Path,
    db_path: &Path,
) -> Result<ConstructRunSummary> {
    let start = Instant::now();
    let puzzles = load_puzzles_csv(puzzles_csv)
        .with_context(|| format!("load puzzles {}", puzzles_csv.display()))?;

    let cfg = ConstructConfig::default();
    let done_cnt = AtomicUsize::new(0);
    let total_cnt = puzzles.len();
    let outputs: Vec<ConstructOutput> = puzzles
        .par_iter()
        .map_init(ConstructWorkspace::default, |ws, puzzle| {
            let out = construct_portfolio_with(puzzle, None, &cfg, ws);
            let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
            if done.is_multiple_of(200) || done == total_cnt {
                eprintln!("[construct] progress {done}/{total_cnt}");
            }
            out
        })
        .collect();

    let mut store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;

    let mut newly_promoted = 0usize;
    let mut certified_tiny = 0usize;
    let mut construct_portfolio_sum = 0usize;
    let mut max_peak_regs = 0u8;

    for (puzzle, out) in puzzles.iter().zip(outputs.iter()) {
        store.upsert_puzzle(puzzle, puzzle.trivial_lower_bound())?;
        let best = out
            .candidates
            .first()
            .with_context(|| format!("no candidate synthesized for {}", puzzle.id))?;
        construct_portfolio_sum += best.program.len();
        max_peak_regs = max_peak_regs.max(best.peak_regs);
        if out.certified_optimal {
            certified_tiny += 1;
        }
        if store.promote_bkp(puzzle, best)? {
            newly_promoted += 1;
        }
        for cand in out.candidates.iter().take(3) {
            let _ = store.insert_elite(&puzzle.id, cand, None);
        }
    }

    let stats = store.stats(Some(false))?;
    Ok(ConstructRunSummary {
        puzzles: puzzles.len(),
        newly_promoted,
        certified_tiny,
        construct_portfolio_sum,
        store_total_ops: stats.total_ops,
        max_peak_regs,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}
