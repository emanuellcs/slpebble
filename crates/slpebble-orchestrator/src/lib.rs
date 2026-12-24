//! Layer 4 lower bounds, quantile calibrator, Thompson Sampling bandit, and CLI runner.

pub mod bandit;
pub mod bounds;
pub mod calibrate;
pub mod campaign;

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
use slpebble_core::zobrist::splitmix64;
use slpebble_core::{
    CandidateDag, DesignTier, Family, LinearProgram, Puzzle, ValueDag, lift_program_to_dag,
    load_practice_puzzles_csv, load_puzzles_csv, load_submission_csv, verify_program,
};
use slpebble_cpsat::{BackendChoice, RecombineConfig, recombine_candidates};
use slpebble_lns::{
    LnsWorkspace, MemeticConfig, TriwalkConfig, mc_split_archive, run_memetic, run_triwalk,
};
use slpebble_mitm_gpu::CpuAffineScanner;
use slpebble_pebble::{
    PebbleResult, canonicalize_pebble_safe, schedule_tier1a, schedule_tier1a_unchecked,
};
use slpebble_store::Store;

pub use bandit::{
    ArmKind, ArmState, OPERATOR_VERSION, PuzzleBucket, PuzzlePrecond, QueueKind,
    check_precondition, seed_baseline_edges, split_delayed_credit,
};
pub use bounds::{ClusterFeature, PuzzleFeatures, compute_hard_lb, extract_features};
pub use calibrate::{
    CalibrateRow, CalibrationArtifact, CalibrationSummary, FamilyQuantileWeights, calibrate_store,
    fit_within_family_artifact, predict_ach_floor,
};
pub use campaign::{CampaignConfig, CampaignSummary, CampaignTelemetry, run_campaign};

/// Returns the base layer identifier after linking all workspace library crates.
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
    pub elites_pruned: usize,
    pub max_peak_regs: u8,
    pub elapsed_sec: f64,
}

/// Configuration for running Union Hypergraph recombination over stored elites.
#[derive(Clone, Debug)]
pub struct RecombinePartitionConfig {
    pub practice: bool,
    pub backend: BackendChoice,
    pub time_limit_secs: f64,
    pub workers: usize,
    pub solver_workers: usize,
    pub max_elites: usize,
}

/// Per-`(Family, DesignTier)` recombination ablation row.
#[derive(Clone, Copy, Debug, Default)]
pub struct RecombineCellStats {
    pub count: usize,
    pub multi_cand_count: usize,
    pub wins: usize,
    pub hard_lb_sum: usize,
    pub before_ops_sum: usize,
    pub after_ops_sum: usize,
    pub max_peak_regs: u8,
}

/// Aggregate summary returned by [`recombine_store_partition`].
#[derive(Clone, Debug)]
pub struct RecombineRunSummary {
    pub puzzles: usize,
    pub multi_cand: usize,
    pub multi_cand_wins: usize,
    pub multi_cand_non_tiny: usize,
    pub multi_cand_non_tiny_wins: usize,
    pub total_wins: usize,
    pub stage1_wins: usize,
    pub stage2_wins: usize,
    pub stage3_wins: usize,
    pub cycle_exhausted: usize,
    pub total_hg_nodes: usize,
    pub total_hg_edges: usize,
    pub total_hard_lb: usize,
    pub before_total_ops: usize,
    pub after_total_ops: usize,
    pub max_peak_regs: u8,
    pub by_family_tier: BTreeMap<(&'static str, &'static str), RecombineCellStats>,
    pub elapsed_sec: f64,
}

/// Configuration for running memetic LNS bursts over stored archive candidates.
#[derive(Clone, Debug)]
pub struct LnsPartitionConfig {
    pub practice: bool,
    pub lns_time_secs: f64,
    pub recombine_time_secs: f64,
    pub backend: BackendChoice,
    pub workers: usize,
    pub solver_workers: usize,
    pub max_elites: usize,
    pub seed: u64,
}

/// Per-`(Family, DesignTier)` LNS ablation row.
#[derive(Clone, Copy, Debug, Default)]
pub struct LnsCellStats {
    pub count: usize,
    pub wins: usize,
    pub hard_lb_sum: usize,
    pub before_ops_sum: usize,
    pub after_ops_sum: usize,
    pub max_peak_regs: u8,
}

/// Aggregate summary returned by [`lns_store_partition`].
#[derive(Clone, Debug)]
pub struct LnsRunSummary {
    pub puzzles: usize,
    pub non_tiny_puzzles: usize,
    pub wins: usize,
    pub op_wins: [usize; 5],
    pub recombine_wins: usize,
    pub bridges_inserted: usize,
    pub elites_inserted: usize,
    pub moves_attempted: usize,
    pub moves_accepted: usize,
    pub total_hard_lb: usize,
    pub before_total_ops: usize,
    pub after_total_ops: usize,
    pub max_peak_regs: u8,
    pub by_family_tier: BTreeMap<(&'static str, &'static str), LnsCellStats>,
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
    benchmark_practice_with(practice_csv, db_path, &ConstructConfig::default())
}

/// Evaluates both the deterministic binary baseline and Layer 1 Solvers A-E with explicit config.
pub fn benchmark_practice_with(
    practice_csv: &Path,
    db_path: Option<&Path>,
    cfg: &ConstructConfig,
) -> Result<PracticeBenchSummary> {
    let start = Instant::now();
    let practice = load_practice_puzzles_csv(practice_csv)
        .with_context(|| format!("load practice {}", practice_csv.display()))?;

    let scanner = CpuAffineScanner::default();
    let done_cnt = AtomicUsize::new(0);
    let total_cnt = practice.len();
    let outcomes: Vec<(CandidateDag, ConstructOutput)> = practice
        .par_iter()
        .map_init(ConstructWorkspace::default, |ws, pp| {
            let base = build_baseline_candidate(&pp.puzzle)
                .expect("deterministic binary baseline always constructs valid program");
            let out = construct_portfolio_with(&pp.puzzle, Some(&scanner), cfg, ws);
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
    construct_scored_into_store_with(puzzles_csv, db_path, &ConstructConfig::default())
}

/// Runs Layer 1 constructors with explicit config across all scored puzzles, promoting improvements
/// and pruning stale bloated elites when newly promoted solutions shrink the incumbent frontier.
pub fn construct_scored_into_store_with(
    puzzles_csv: &Path,
    db_path: &Path,
    cfg: &ConstructConfig,
) -> Result<ConstructRunSummary> {
    let start = Instant::now();
    let puzzles = load_puzzles_csv(puzzles_csv)
        .with_context(|| format!("load puzzles {}", puzzles_csv.display()))?;

    let scanner = CpuAffineScanner::default();
    let done_cnt = AtomicUsize::new(0);
    let total_cnt = puzzles.len();
    let outputs: Vec<ConstructOutput> = puzzles
        .par_iter()
        .map_init(ConstructWorkspace::default, |ws, puzzle| {
            let out = construct_portfolio_with(puzzle, Some(&scanner), cfg, ws);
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
        for cand in out.candidates.iter().take(6) {
            let _ = store.insert_elite(&puzzle.id, cand, None);
        }
    }

    let elites_pruned = if newly_promoted > 0 {
        store.prune_elites(None, 16, 1.5, 16)?
    } else {
        0
    };

    let stats = store.stats(Some(false))?;
    Ok(ConstructRunSummary {
        puzzles: puzzles.len(),
        newly_promoted,
        certified_tiny,
        construct_portfolio_sum,
        store_total_ops: stats.total_ops,
        elites_pruned,
        max_peak_regs,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}

struct RecombineTaskInput {
    puzzle: Puzzle,
    family: Option<Family>,
    design_tier: Option<DesignTier>,
    hard_lb: usize,
    incumbent_ops: usize,
    incumbent_peak: u8,
    candidates: Vec<CandidateDag>,
    bridges: Vec<slpebble_store::HypergraphBridge>,
}

struct RecombineTaskOutput {
    puzzle: Puzzle,
    family: Option<Family>,
    design_tier: Option<DesignTier>,
    hard_lb: usize,
    before_ops: usize,
    after_ops: usize,
    multi_cand: bool,
    improved: bool,
    stage_won: u8,
    cycle_exhausted: bool,
    hg_nodes: usize,
    hg_edges: usize,
    peak_regs: u8,
    candidate: Option<CandidateDag>,
}

/// Fast-path candidate bundle returned for worker hydration without blocking the dispatcher.
pub type DeferredElite = (ValueDag, u8, String);

/// Return tuple for [`load_candidates_with_deferred`]: hydrated candidates, deferred elites,
/// bridges, best-known op count, and best-known peak register pressure.
pub type LoadedDeferredCandidates = (
    Vec<CandidateDag>,
    Vec<DeferredElite>,
    Vec<slpebble_store::HypergraphBridge>,
    usize,
    u8,
);

/// Loads BKP + archived elites for `puzzle` without running slow Tier 2B rematerialization on the caller thread,
/// sorting before deduplication and returning any non-Tier-1A elites for background worker hydration.
pub fn load_candidates_with_deferred(
    store: &Store,
    puzzle: &Puzzle,
    max_elites: usize,
) -> Result<LoadedDeferredCandidates> {
    let bkp_opt = store.load_bkp(&puzzle.id)?;
    let elites = store.load_elites(&puzzle.id, max_elites)?;
    let bridges = store.load_bridges(&puzzle.id)?;

    let mut candidates = Vec::with_capacity(elites.len() + 1);
    let mut deferred = Vec::new();
    if let Some((prog, peak)) = bkp_opt.as_ref()
        && let Ok(dag) = lift_program_to_dag(puzzle, prog)
    {
        candidates.push(CandidateDag {
            dag,
            program: prog.clone(),
            peak_regs: *peak,
            provenance: "store_bkp".to_owned(),
            discovery_cost_sec: 0.0,
        });
    }
    for e in elites {
        if let Ok(PebbleResult::Feasible { program, peak_regs }) = schedule_tier1a_unchecked(&e.dag)
        {
            candidates.push(CandidateDag {
                dag: e.dag,
                program,
                peak_regs,
                provenance: e.provenance,
                discovery_cost_sec: 0.0,
            });
        } else {
            deferred.push((e.dag, e.peak_regs, e.provenance));
        }
    }
    candidates.sort_unstable_by_key(|c| (c.dag.edge_hash, c.dag.op_count(), c.peak_regs));
    candidates.dedup_by(|a, b| {
        a.dag.edge_hash == b.dag.edge_hash && a.dag.op_count() == b.dag.op_count()
    });
    candidates.sort_unstable_by_key(|c| (c.program.len(), c.peak_regs, c.dag.bit_sum()));

    let (inc_ops, inc_peak) = bkp_opt
        .as_ref()
        .map_or_else(|| (usize::MAX, 48u8), |(p, pk)| (p.len(), *pk));
    Ok((candidates, deferred, bridges, inc_ops, inc_peak))
}

/// Loads deduplicated Tier-1A-ready candidates ordered best-first for `puzzle`.
pub fn load_candidates_for_puzzle(
    store: &Store,
    puzzle: &Puzzle,
    max_elites: usize,
) -> Result<(
    Vec<CandidateDag>,
    Vec<slpebble_store::HypergraphBridge>,
    usize,
    u8,
)> {
    let (candidates, _, bridges, inc_ops, inc_peak) =
        load_candidates_with_deferred(store, puzzle, max_elites)?;
    Ok((candidates, bridges, inc_ops, inc_peak))
}

fn load_partition_tasks(
    store: &Store,
    practice: bool,
    max_elites: usize,
) -> Result<Vec<RecombineTaskInput>> {
    let mut tasks = Vec::new();
    if practice {
        for pp in store.load_practice_puzzles()? {
            let (candidates, bridges, inc_ops, inc_peak) =
                load_candidates_for_puzzle(store, &pp.puzzle, max_elites)?;
            tasks.push(RecombineTaskInput {
                puzzle: pp.puzzle,
                family: Some(pp.family),
                design_tier: Some(pp.design_tier),
                hard_lb: pp.lower_bound,
                incumbent_ops: inc_ops,
                incumbent_peak: inc_peak,
                candidates,
                bridges,
            });
        }
    } else {
        for (puzzle, hard_lb) in store.load_puzzles(Some(false))? {
            let (candidates, bridges, inc_ops, inc_peak) =
                load_candidates_for_puzzle(store, &puzzle, max_elites)?;
            tasks.push(RecombineTaskInput {
                puzzle,
                family: None,
                design_tier: None,
                hard_lb,
                incumbent_ops: inc_ops,
                incumbent_peak: inc_peak,
                candidates,
                bridges,
            });
        }
    }
    Ok(tasks)
}

/// Runs exact Steiner-DAG Union Hypergraph recombination across stored `elite_archive` sets
/// in either the practice (`practice == true`) or scored partition of `db_path`.
pub fn recombine_store_partition(
    db_path: &Path,
    cfg: &RecombinePartitionConfig,
) -> Result<RecombineRunSummary> {
    let start = Instant::now();
    let mut store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;
    let tasks = load_partition_tasks(&store, cfg.practice, cfg.max_elites)?;

    let total_tasks = tasks.len();
    let done_cnt = AtomicUsize::new(0);
    let win_cnt = AtomicUsize::new(0);
    let rcfg = RecombineConfig {
        backend: cfg.backend.clone(),
        time_limit_secs: cfg.time_limit_secs,
        num_workers: cfg.solver_workers.max(1),
        seed: 42,
        ..RecombineConfig::default()
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.workers.max(1))
        .build()
        .context("build recombine rayon pool")?;

    let results: Vec<RecombineTaskOutput> = pool.install(|| {
        tasks
            .into_par_iter()
            .map(|task| {
                let before_ops = task
                    .candidates
                    .iter()
                    .map(|c| c.program.len())
                    .min()
                    .unwrap_or(task.incumbent_ops)
                    .min(task.incumbent_ops);
                let multi_cand = task.candidates.len() >= 2;
                let mut out_row = RecombineTaskOutput {
                    puzzle: task.puzzle,
                    family: task.family,
                    design_tier: task.design_tier,
                    hard_lb: task.hard_lb,
                    before_ops,
                    after_ops: before_ops,
                    multi_cand,
                    improved: false,
                    stage_won: 0,
                    cycle_exhausted: false,
                    hg_nodes: 0,
                    hg_edges: 0,
                    peak_regs: task.incumbent_peak,
                    candidate: None,
                };

                if !task.candidates.is_empty()
                    && let Ok(rec) = recombine_candidates(
                        &out_row.puzzle,
                        &task.candidates,
                        &task.bridges,
                        &rcfg,
                    )
                {
                    out_row.cycle_exhausted = rec.cycle_exhausted;
                    out_row.hg_nodes = rec.hypergraph_nodes;
                    out_row.hg_edges = rec.hypergraph_edges;
                    let new_ops = rec.candidate.program.len();
                    if new_ops < before_ops {
                        out_row.after_ops = new_ops;
                        out_row.improved = true;
                        out_row.stage_won = rec.stage_won;
                        out_row.peak_regs = rec.candidate.peak_regs;
                        out_row.candidate = Some(rec.candidate);
                        win_cnt.fetch_add(1, Ordering::Relaxed);
                    }
                }

                let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if done.is_multiple_of(25) || done == total_tasks {
                    let wins = win_cnt.load(Ordering::Relaxed);
                    eprintln!(
                        "[recombine] progress {done}/{total_tasks} wins={wins} elapsed={:.1}s",
                        start.elapsed().as_secs_f64()
                    );
                }
                out_row
            })
            .collect()
    });

    let mut total_wins = 0usize;
    let mut multi_cand = 0usize;
    let mut multi_cand_wins = 0usize;
    let mut multi_cand_non_tiny = 0usize;
    let mut multi_cand_non_tiny_wins = 0usize;
    let mut stage1_wins = 0usize;
    let mut stage2_wins = 0usize;
    let mut stage3_wins = 0usize;
    let mut cycle_exhausted = 0usize;
    let mut total_hg_nodes = 0usize;
    let mut total_hg_edges = 0usize;
    let mut total_hard_lb = 0usize;
    let mut before_total_ops = 0usize;
    let mut after_total_ops = 0usize;
    let mut max_peak_regs = 0u8;
    let mut by_family_tier: BTreeMap<(&'static str, &'static str), RecombineCellStats> =
        BTreeMap::new();

    for row in results {
        total_hard_lb += row.hard_lb;
        before_total_ops += row.before_ops;
        after_total_ops += row.after_ops;
        max_peak_regs = max_peak_regs.max(row.peak_regs);
        total_hg_nodes += row.hg_nodes;
        total_hg_edges += row.hg_edges;
        if row.cycle_exhausted {
            cycle_exhausted += 1;
        }
        if row.improved {
            total_wins += 1;
            match row.stage_won {
                1 => stage1_wins += 1,
                2 => stage2_wins += 1,
                3 => stage3_wins += 1,
                _ => {}
            }
            if let Some(ref cand) = row.candidate {
                let _ = store.promote_bkp(&row.puzzle, cand)?;
                let _ = store.insert_elite(&row.puzzle.id, cand, None);
            }
        }
        if row.multi_cand {
            multi_cand += 1;
            if row.improved {
                multi_cand_wins += 1;
            }
        }
        if let (Some(fam), Some(tier)) = (row.family, row.design_tier) {
            if fam != Family::Tiny && row.multi_cand {
                multi_cand_non_tiny += 1;
                if row.improved {
                    multi_cand_non_tiny_wins += 1;
                }
            }
            let cell = by_family_tier
                .entry((fam.as_str(), tier.as_str()))
                .or_default();
            cell.count += 1;
            if row.multi_cand {
                cell.multi_cand_count += 1;
            }
            if row.improved {
                cell.wins += 1;
            }
            cell.hard_lb_sum += row.hard_lb;
            cell.before_ops_sum += row.before_ops;
            cell.after_ops_sum += row.after_ops;
            cell.max_peak_regs = cell.max_peak_regs.max(row.peak_regs);
        }
    }

    Ok(RecombineRunSummary {
        puzzles: total_tasks,
        multi_cand,
        multi_cand_wins,
        multi_cand_non_tiny,
        multi_cand_non_tiny_wins,
        total_wins,
        stage1_wins,
        stage2_wins,
        stage3_wins,
        cycle_exhausted,
        total_hg_nodes,
        total_hg_edges,
        total_hard_lb,
        before_total_ops,
        after_total_ops,
        max_peak_regs,
        by_family_tier,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}

struct LnsTaskOutput {
    puzzle: Puzzle,
    family: Option<Family>,
    design_tier: Option<DesignTier>,
    hard_lb: usize,
    before_ops: usize,
    after_ops: usize,
    peak_regs: u8,
    improved: bool,
    best: Option<CandidateDag>,
    elites: Vec<CandidateDag>,
    bridges: Vec<slpebble_store::HypergraphBridge>,
    op_wins: [usize; 5],
    recombine_wins: usize,
    moves_attempted: usize,
    moves_accepted: usize,
}

/// Runs the 3-wave memetic LNS engine across stored archives in `db_path` (practice or scored).
pub fn lns_store_partition(db_path: &Path, cfg: &LnsPartitionConfig) -> Result<LnsRunSummary> {
    let start = Instant::now();
    let mut store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;
    let tasks = load_partition_tasks(&store, cfg.practice, cfg.max_elites)?;

    let total_tasks = tasks.len();
    let done_cnt = AtomicUsize::new(0);
    let win_cnt = AtomicUsize::new(0);

    let mcfg = MemeticConfig {
        lns_time_secs: cfg.lns_time_secs,
        recombine_time_secs: cfg.recombine_time_secs,
        recombine_backend: cfg.backend.clone(),
        recombine_workers: cfg.solver_workers.max(1),
        max_recombine_elites: cfg.max_elites.max(2),
        seed: cfg.seed,
        ..MemeticConfig::default()
    };

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.workers.max(1))
        .build()
        .context("build lns rayon pool")?;
    let scanner = CpuAffineScanner::default();

    let results: Vec<LnsTaskOutput> = pool.install(|| {
        tasks
            .into_par_iter()
            .enumerate()
            .map_init(LnsWorkspace::default, |ws, (idx, task)| {
                let before_ops = task
                    .candidates
                    .iter()
                    .map(|c| c.program.len())
                    .min()
                    .unwrap_or(task.incumbent_ops)
                    .min(task.incumbent_ops);
                let mut out_row = LnsTaskOutput {
                    puzzle: task.puzzle,
                    family: task.family,
                    design_tier: task.design_tier,
                    hard_lb: task.hard_lb,
                    before_ops,
                    after_ops: before_ops,
                    peak_regs: task.incumbent_peak,
                    improved: false,
                    best: None,
                    elites: Vec::new(),
                    bridges: Vec::new(),
                    op_wins: [0; 5],
                    recombine_wins: 0,
                    moves_attempted: 0,
                    moves_accepted: 0,
                };

                let skip = task.family == Some(Family::Tiny) || before_ops <= task.hard_lb;
                if !skip && !task.candidates.is_empty() {
                    let local_cfg = MemeticConfig {
                        seed: splitmix64(mcfg.seed ^ (idx as u64)),
                        ..mcfg.clone()
                    };
                    let mem = run_memetic(
                        &out_row.puzzle,
                        &task.candidates,
                        &task.bridges,
                        Some(&scanner),
                        &local_cfg,
                        ws,
                    );
                    out_row.op_wins = mem.op_wins;
                    out_row.recombine_wins = mem.recombine_wins;
                    out_row.moves_attempted = mem.moves_attempted;
                    out_row.moves_accepted = mem.moves_accepted;
                    out_row.elites = mem.elites;
                    out_row.bridges = mem.bridges;

                    let new_ops = mem.best.program.len();
                    if new_ops < before_ops
                        || (new_ops == before_ops && mem.best.peak_regs < task.incumbent_peak)
                    {
                        out_row.after_ops = new_ops;
                        out_row.peak_regs = mem.best.peak_regs;
                        out_row.improved = new_ops < before_ops;
                        out_row.best = Some(mem.best);
                        if out_row.improved {
                            win_cnt.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }

                let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if done.is_multiple_of(25) || done == total_tasks {
                    let wins = win_cnt.load(Ordering::Relaxed);
                    eprintln!(
                        "[lns] progress {done}/{total_tasks} wins={wins} elapsed={:.1}s",
                        start.elapsed().as_secs_f64()
                    );
                }
                out_row
            })
            .collect()
    });

    let mut non_tiny_puzzles = 0usize;
    let mut wins = 0usize;
    let mut op_wins = [0usize; 5];
    let mut recombine_wins = 0usize;
    let mut bridges_inserted = 0usize;
    let mut elites_inserted = 0usize;
    let mut moves_attempted = 0usize;
    let mut moves_accepted = 0usize;
    let mut total_hard_lb = 0usize;
    let mut before_total_ops = 0usize;
    let mut after_total_ops = 0usize;
    let mut max_peak_regs = 0u8;
    let mut by_family_tier: BTreeMap<(&'static str, &'static str), LnsCellStats> = BTreeMap::new();

    for row in results {
        total_hard_lb += row.hard_lb;
        before_total_ops += row.before_ops;
        after_total_ops += row.after_ops;
        max_peak_regs = max_peak_regs.max(row.peak_regs);
        for (i, w) in row.op_wins.iter().enumerate() {
            op_wins[i] += *w;
        }
        recombine_wins += row.recombine_wins;
        moves_attempted += row.moves_attempted;
        moves_accepted += row.moves_accepted;
        if row.improved {
            wins += 1;
        }
        if let Some(ref best) = row.best {
            let _ = store.promote_bkp(&row.puzzle, best)?;
        }
        for e in &row.elites {
            if store.insert_elite(&row.puzzle.id, e, None)? {
                elites_inserted += 1;
            }
        }
        if !row.bridges.is_empty() {
            bridges_inserted += store.insert_bridges(&row.puzzle.id, &row.bridges)?;
        }

        if let (Some(fam), Some(tier)) = (row.family, row.design_tier) {
            if fam != Family::Tiny {
                non_tiny_puzzles += 1;
            }
            let cell = by_family_tier
                .entry((fam.as_str(), tier.as_str()))
                .or_default();
            cell.count += 1;
            if row.improved {
                cell.wins += 1;
            }
            cell.hard_lb_sum += row.hard_lb;
            cell.before_ops_sum += row.before_ops;
            cell.after_ops_sum += row.after_ops;
            cell.max_peak_regs = cell.max_peak_regs.max(row.peak_regs);
        }
    }

    Ok(LnsRunSummary {
        puzzles: total_tasks,
        non_tiny_puzzles,
        wins,
        op_wins,
        recombine_wins,
        bridges_inserted,
        elites_inserted,
        moves_attempted,
        moves_accepted,
        total_hard_lb,
        before_total_ops,
        after_total_ops,
        max_peak_regs,
        by_family_tier,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}

/// Configuration for running `triwalk` (+ optional `mc_split`) across a stored DB partition.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug)]
pub struct TriwalkPartitionConfig {
    /// Target `practice` partition (`is_practice = 1`) when true, else scored (`is_practice = 0`).
    pub practice: bool,
    /// Per-puzzle `triwalk` wall-clock budget in seconds.
    pub time_limit_secs: f64,
    /// Parallel Rayon worker threads.
    pub workers: usize,
    /// Maximum stored elites loaded per puzzle (also used for `mc_split`).
    pub max_elites: usize,
    /// Deterministic base PRNG seed.
    pub seed: u64,
    /// Initial geometric uphill acceptance probability.
    pub p_up_start: f64,
    /// Final geometric uphill acceptance probability.
    pub p_up_end: f64,
    /// Run `mc_split` lineage crossover before `triwalk` when multiple elites exist.
    pub enable_mc_split: bool,
    /// Enable `(2,2)` lateral split and Horner chain deep-rebuild hook during `triwalk`.
    pub enable_deep_rebuild: bool,
    /// Prefer CUDA deep-rebuild kernels when compiled with `--features cuda`.
    pub use_cuda: bool,
    /// Enable register-aware energy (`reg_cost`) and bottleneck repair inside `triwalk`.
    pub reg_aware: bool,
    /// Maximum temporary register overflow above 48 permitted inside `triwalk`.
    pub max_overflow: usize,
    /// Base penalty weight on `reg_cost` inside `triwalk`.
    pub lambda_reg: f64,
    /// Skip puzzles whose incumbent op count is strictly below `min_ops`.
    pub min_ops: usize,
}

impl Default for TriwalkPartitionConfig {
    fn default() -> Self {
        Self {
            practice: false,
            time_limit_secs: 0.8,
            workers: 8,
            max_elites: 8,
            seed: 2026,
            p_up_start: 0.02,
            p_up_end: 0.0005,
            enable_mc_split: true,
            enable_deep_rebuild: true,
            use_cuda: false,
            reg_aware: true,
            max_overflow: 3,
            lambda_reg: 0.03,
            min_ops: 0,
        }
    }
}

/// Aggregated metrics returned by [`triwalk_store_partition`].
#[derive(Clone, Debug)]
pub struct TriwalkRunSummary {
    /// Total puzzles in the partition.
    pub puzzles: usize,
    /// Puzzles actually run through `triwalk` / `mc_split`.
    pub active_puzzles: usize,
    /// Strict op-count wins promoted into `bkp`.
    pub wins: usize,
    /// Strict wins produced directly by `mc_split` crossover.
    pub mc_split_wins: usize,
    /// Distinct elites newly stored in `elite_archive`.
    pub elites_inserted: usize,
    /// Total annealing move proposals attempted.
    pub steps_attempted: usize,
    /// Total annealing moves accepted.
    pub moves_accepted: usize,
    /// Accepted `+1` op uphill transitions.
    pub uphill_accepted: usize,
    /// Total 48-register schedule checks across `< 150`-op incumbents.
    pub checks_lt150: usize,
    /// Feasible 48-register schedule checks across `< 150`-op incumbents.
    pub feasible_lt150: usize,
    /// Total 48-register schedule checks across `>= 150`-op incumbents.
    pub checks_ge150: usize,
    /// Feasible 48-register schedule checks across `>= 150`-op incumbents.
    pub feasible_ge150: usize,
    /// Accepted transitions moving from `<= 48` registers into `> 48` registers.
    pub overflow_excursions: usize,
    /// Accepted transitions repairing from `> 48` registers back to `<= 48` registers.
    pub overflow_repairs: usize,
    /// Strictly valid Tier 2B rematerialization rescues recorded.
    pub tier2b_rescues: usize,
    /// Sum of certified Tier A lower bounds.
    pub total_hard_lb: usize,
    /// Total ops across the partition before `triwalk`.
    pub before_total_ops: usize,
    /// Total ops across the partition after `triwalk`.
    pub after_total_ops: usize,
    /// Maximum register peak observed after promotion.
    pub max_peak_regs: u8,
    /// Per-(family, tier) breakdown (populated for practice metadata).
    pub by_family_tier: BTreeMap<(&'static str, &'static str), LnsCellStats>,
    /// Elapsed wall-clock seconds.
    pub elapsed_sec: f64,
}

struct TriwalkTaskOutput {
    puzzle: Puzzle,
    family: Option<Family>,
    design_tier: Option<DesignTier>,
    hard_lb: usize,
    before_ops: usize,
    after_ops: usize,
    peak_regs: u8,
    active: bool,
    improved: bool,
    mc_split_won: bool,
    best: Option<CandidateDag>,
    elites: Vec<CandidateDag>,
    steps_attempted: usize,
    moves_accepted: usize,
    uphill_accepted: usize,
    schedule_checks: usize,
    schedule_feasible: usize,
    overflow_excursions: usize,
    overflow_repairs: usize,
    tier2b_rescues: usize,
}

pub(crate) struct DeepRebuildBridge {
    cpu: slpebble_mitm_gpu::CpuDeepRebuilder,
    #[cfg(feature = "cuda")]
    cuda: Option<slpebble_mitm_gpu::CudaDeepRebuilder>,
}

impl DeepRebuildBridge {
    pub(crate) fn new(use_cuda: bool) -> Self {
        let cpu = slpebble_mitm_gpu::CpuDeepRebuilder::new(
            slpebble_mitm_gpu::DeepRebuildConfig::fast_cpu(),
        );
        #[cfg(feature = "cuda")]
        let cuda = if use_cuda {
            match slpebble_mitm_gpu::CudaDeepRebuilder::try_new(
                0,
                slpebble_mitm_gpu::DeepRebuildConfig::gpu_default(),
            ) {
                Ok(dev) => Some(dev),
                Err(err) => {
                    tracing::warn!(
                        "CUDA deep rebuild initialization unavailable ({err}); falling back to CPU"
                    );
                    None
                }
            }
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        if use_cuda {
            tracing::warn!("built without `--features cuda`; running deep rebuild on CPU");
        }
        Self {
            cpu,
            #[cfg(feature = "cuda")]
            cuda,
        }
    }
}

thread_local! {
    static DEEP_REBUILD_SCRATCH: std::cell::RefCell<slpebble_mitm_cpu::FrontierScratch> =
        std::cell::RefCell::new(slpebble_mitm_cpu::FrontierScratch::with_capacity(8_192));
}

impl slpebble_lns::DeepRebuildHook for DeepRebuildBridge {
    fn is_accelerated(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.cuda.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    fn rebuild_value(
        &self,
        v_keep: &[u64],
        target: u64,
        value_limit: u64,
        max_steps: usize,
    ) -> Vec<slpebble_lns::DeepRebuildCandidate> {
        #[cfg(feature = "cuda")]
        if let Some(ref dev) = self.cuda {
            match dev.try_rebuild(v_keep, target, value_limit, max_steps) {
                Ok(hits) => {
                    return hits
                        .into_iter()
                        .map(|h| slpebble_lns::DeepRebuildCandidate { steps: h.steps })
                        .collect();
                }
                Err(err) => {
                    tracing::warn!("CudaDeepRebuilder failed ({err}); falling back to CPU");
                }
            }
        }
        DEEP_REBUILD_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            self.cpu
                .rebuild_with_scratch(v_keep, target, value_limit, max_steps, &mut scratch)
                .into_iter()
                .map(|h| slpebble_lns::DeepRebuildCandidate { steps: h.steps })
                .collect()
        })
    }
}

/// Runs `triwalk` (and optional `mc_split` crossover) in parallel over a stored DB partition.
pub fn triwalk_store_partition(
    db_path: &Path,
    cfg: &TriwalkPartitionConfig,
) -> Result<TriwalkRunSummary> {
    let start = Instant::now();
    let mut store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;
    let tasks = load_partition_tasks(&store, cfg.practice, cfg.max_elites.max(2))?;

    let total_tasks = tasks.len();
    let done_cnt = AtomicUsize::new(0);
    let win_cnt = AtomicUsize::new(0);
    let hook_storage = cfg
        .enable_deep_rebuild
        .then(|| DeepRebuildBridge::new(cfg.use_cuda));
    let hook_ref: Option<&dyn slpebble_lns::DeepRebuildHook> = hook_storage
        .as_ref()
        .map(|h| h as &dyn slpebble_lns::DeepRebuildHook);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.workers.max(1))
        .build()
        .context("build triwalk rayon pool")?;

    let results: Vec<TriwalkTaskOutput> = pool.install(|| {
        tasks
            .into_par_iter()
            .enumerate()
            .map_init(LnsWorkspace::default, |ws, (idx, task)| {
                let before_ops = task
                    .candidates
                    .iter()
                    .map(|c| c.program.len())
                    .min()
                    .unwrap_or(task.incumbent_ops)
                    .min(task.incumbent_ops);
                let mut out = TriwalkTaskOutput {
                    puzzle: task.puzzle,
                    family: task.family,
                    design_tier: task.design_tier,
                    hard_lb: task.hard_lb,
                    before_ops,
                    after_ops: before_ops,
                    peak_regs: task.incumbent_peak,
                    active: false,
                    improved: false,
                    mc_split_won: false,
                    best: None,
                    elites: Vec::new(),
                    steps_attempted: 0,
                    moves_accepted: 0,
                    uphill_accepted: 0,
                    schedule_checks: 0,
                    schedule_feasible: 0,
                    overflow_excursions: 0,
                    overflow_repairs: 0,
                    tier2b_rescues: 0,
                };

                let skip = task.family == Some(Family::Tiny)
                    || before_ops <= task.hard_lb
                    || before_ops < cfg.min_ops
                    || task.candidates.is_empty();
                if !skip {
                    out.active = true;
                    let mut start_cand = task
                        .candidates
                        .iter()
                        .min_by_key(|c| (c.program.len(), c.peak_regs, c.dag.bit_sum()))
                        .expect("non-empty candidates")
                        .clone();
                    let mut extra_elites = Vec::new();
                    if cfg.enable_mc_split && task.candidates.len() >= 2 {
                        for child in mc_split_archive(&out.puzzle, &task.candidates, 6) {
                            if (child.program.len(), child.peak_regs, child.dag.bit_sum())
                                < (
                                    start_cand.program.len(),
                                    start_cand.peak_regs,
                                    start_cand.dag.bit_sum(),
                                )
                            {
                                if child.program.len() < before_ops {
                                    out.mc_split_won = true;
                                }
                                start_cand = child.clone();
                            }
                            extra_elites.push(child);
                        }
                    }

                    let tw_cfg = TriwalkConfig {
                        time_limit_secs: cfg.time_limit_secs,
                        p_up_start: cfg.p_up_start,
                        p_up_end: cfg.p_up_end,
                        reg_aware: cfg.reg_aware,
                        max_overflow: cfg.max_overflow,
                        lambda_reg: cfg.lambda_reg,
                        seed: splitmix64(cfg.seed ^ (idx as u64)),
                        ..TriwalkConfig::default()
                    };
                    let tw = run_triwalk(&out.puzzle, &start_cand, hook_ref, &tw_cfg, ws);
                    out.steps_attempted = tw.steps_attempted;
                    out.moves_accepted = tw.moves_accepted;
                    out.uphill_accepted = tw.uphill_accepted;
                    out.schedule_checks = tw.schedule_checks;
                    out.schedule_feasible = tw.schedule_feasible;
                    out.overflow_excursions = tw.overflow_excursions;
                    out.overflow_repairs = tw.overflow_repairs;
                    out.tier2b_rescues = tw.tier2b_rescues;
                    out.elites.extend(extra_elites);
                    out.elites.extend(tw.elites);

                    let new_ops = tw.best.program.len();
                    if new_ops < before_ops
                        || (new_ops == before_ops && tw.best.peak_regs < task.incumbent_peak)
                    {
                        out.after_ops = new_ops;
                        out.peak_regs = tw.best.peak_regs;
                        out.improved = new_ops < before_ops;
                        out.best = Some(tw.best);
                        if out.improved {
                            win_cnt.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }

                let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                if done.is_multiple_of(50) || done == total_tasks {
                    let wins = win_cnt.load(Ordering::Relaxed);
                    eprintln!(
                        "[triwalk] progress {done}/{total_tasks} wins={wins} elapsed={:.1}s",
                        start.elapsed().as_secs_f64()
                    );
                }
                out
            })
            .collect()
    });

    let mut active_puzzles = 0usize;
    let mut wins = 0usize;
    let mut mc_split_wins = 0usize;
    let mut elites_inserted = 0usize;
    let mut steps_attempted = 0usize;
    let mut moves_accepted = 0usize;
    let mut uphill_accepted = 0usize;
    let mut checks_lt150 = 0usize;
    let mut feasible_lt150 = 0usize;
    let mut checks_ge150 = 0usize;
    let mut feasible_ge150 = 0usize;
    let mut overflow_excursions = 0usize;
    let mut overflow_repairs = 0usize;
    let mut tier2b_rescues = 0usize;
    let mut total_hard_lb = 0usize;
    let mut before_total_ops = 0usize;
    let mut after_total_ops = 0usize;
    let mut max_peak_regs = 0u8;
    let mut by_family_tier: BTreeMap<(&'static str, &'static str), LnsCellStats> = BTreeMap::new();

    for row in results {
        total_hard_lb += row.hard_lb;
        before_total_ops += row.before_ops;
        after_total_ops += row.after_ops;
        max_peak_regs = max_peak_regs.max(row.peak_regs);
        if row.active {
            active_puzzles += 1;
        }
        steps_attempted += row.steps_attempted;
        moves_accepted += row.moves_accepted;
        uphill_accepted += row.uphill_accepted;
        if row.before_ops < 150 {
            checks_lt150 += row.schedule_checks;
            feasible_lt150 += row.schedule_feasible;
        } else {
            checks_ge150 += row.schedule_checks;
            feasible_ge150 += row.schedule_feasible;
        }
        overflow_excursions += row.overflow_excursions;
        overflow_repairs += row.overflow_repairs;
        tier2b_rescues += row.tier2b_rescues;
        if row.mc_split_won {
            mc_split_wins += 1;
        }
        if row.improved {
            wins += 1;
        }
        if let Some(ref best) = row.best {
            let _ = store.promote_bkp(&row.puzzle, best)?;
        }
        for e in &row.elites {
            if store.insert_elite(&row.puzzle.id, e, None)? {
                elites_inserted += 1;
            }
        }
        if let (Some(fam), Some(tier)) = (row.family, row.design_tier) {
            let cell = by_family_tier
                .entry((fam.as_str(), tier.as_str()))
                .or_default();
            cell.count += 1;
            if row.improved {
                cell.wins += 1;
            }
            cell.hard_lb_sum += row.hard_lb;
            cell.before_ops_sum += row.before_ops;
            cell.after_ops_sum += row.after_ops;
            cell.max_peak_regs = cell.max_peak_regs.max(row.peak_regs);
        }
    }

    Ok(TriwalkRunSummary {
        puzzles: total_tasks,
        active_puzzles,
        wins,
        mc_split_wins,
        elites_inserted,
        steps_attempted,
        moves_accepted,
        uphill_accepted,
        checks_lt150,
        feasible_lt150,
        checks_ge150,
        feasible_ge150,
        overflow_excursions,
        overflow_repairs,
        tier2b_rescues,
        total_hard_lb,
        before_total_ops,
        after_total_ops,
        max_peak_regs,
        by_family_tier,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}
