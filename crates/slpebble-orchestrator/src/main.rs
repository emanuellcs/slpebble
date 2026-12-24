//! CLI entrypoint for `SLPebble` construction, recombination, LNS, calibration, campaigns, and export.

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use slpebble_construct::ConstructConfig;
use slpebble_cpsat::{BackendChoice, ortools_enabled};
use slpebble_orchestrator::{
    CampaignConfig, LnsPartitionConfig, RecombinePartitionConfig, TriwalkPartitionConfig,
    benchmark_practice_with, calibrate_store, construct_scored_into_store_with, core_layer,
    lift_baseline_into_store, lns_store_partition, recombine_store_partition, run_campaign,
    triwalk_store_partition,
};
use slpebble_store::Store;

#[derive(Clone, Copy, Debug, ValueEnum)]
enum CliBackend {
    Microlp,
    Pumpkin,
    Subprocess,
    Ortools,
}

#[derive(Parser)]
#[command(name = "slpebble", about = "SLPebble solver and campaign orchestrator")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Lift, canonicalize, and re-pebble a baseline submission CSV into the SQLite store.
    LiftBaseline {
        /// Path to `puzzles.csv`.
        #[arg(long)]
        puzzles: PathBuf,
        /// Optional path to `practice_puzzles.csv`.
        #[arg(long)]
        practice: Option<PathBuf>,
        /// Path to `sample_submission.csv`.
        #[arg(long)]
        sample: PathBuf,
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Optional path to export `submission.csv` immediately after lifting.
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Construct Layer 1 portfolios across all scored puzzles and promote improvements into SQLite.
    Construct {
        /// Path to `puzzles.csv`.
        #[arg(long)]
        puzzles: PathBuf,
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Deterministic seed propagated to randomized constructor restarts.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Number of Backward Beam-Dictionary restarts (`1` runs deterministic base configs).
        #[arg(long, default_value_t = 1)]
        beam_restarts: usize,
        /// Optional path to export `submission.csv` immediately after construction.
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Run deterministic binary baseline and Layer 1 constructors across all 200 practice puzzles.
    BenchPractice {
        /// Path to `practice_puzzles.csv`.
        #[arg(long)]
        practice: PathBuf,
        /// Optional SQLite WAL database path to persist practice BKPs and elites.
        #[arg(long)]
        db: Option<PathBuf>,
        /// Deterministic seed propagated to randomized constructor restarts.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Number of Backward Beam-Dictionary restarts (`1` runs deterministic base configs).
        #[arg(long, default_value_t = 1)]
        beam_restarts: usize,
    },
    /// Run exact Union Hypergraph recombination over stored `elite_archive` sets.
    Recombine {
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Run over the practice partition (`is_practice = 1`) instead of scored puzzles.
        #[arg(long, default_value_t = false)]
        practice: bool,
        /// Solver backend (`microlp`, `pumpkin`, `subprocess`, `ortools`).
        #[arg(long, value_enum)]
        backend: Option<CliBackend>,
        /// Command tokens for `--backend subprocess` (whitespace separated).
        #[arg(long, default_value = "/opt/venv/bin/python scripts/solve_exact.py")]
        subprocess_cmd: String,
        /// Per-puzzle solver timeout in seconds.
        #[arg(long, default_value_t = 1.5)]
        time_limit: f64,
        /// Parallel puzzle worker count.
        #[arg(long, default_value_t = 4)]
        workers: usize,
        /// Internal solver threads per puzzle.
        #[arg(long, default_value_t = 2)]
        solver_workers: usize,
        /// Maximum candidate elites loaded per puzzle.
        #[arg(long, default_value_t = 6)]
        max_elites: usize,
        /// Optional path to export `submission.csv` after scored recombination.
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Run 3-wave memetic LNS bursts (`slpebble-lns`) over stored archive candidates.
    Lns {
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Run over the practice partition (`is_practice = 1`) instead of scored puzzles.
        #[arg(long, default_value_t = false)]
        practice: bool,
        /// Per-puzzle LNS time budget in seconds.
        #[arg(long, default_value_t = 0.6)]
        time_limit: f64,
        /// Optional Wave 2 recombination budget in seconds (`0.0` runs pure LNS).
        #[arg(long, default_value_t = 0.4)]
        recombine_time: f64,
        /// Wave 2 solver backend (`microlp`, `pumpkin`, `subprocess`, `ortools`).
        #[arg(long, value_enum)]
        backend: Option<CliBackend>,
        /// Command tokens for `--backend subprocess` (whitespace separated).
        #[arg(long, default_value = "/opt/venv/bin/python scripts/solve_exact.py")]
        subprocess_cmd: String,
        /// Parallel puzzle worker count.
        #[arg(long, default_value_t = 8)]
        workers: usize,
        /// Internal solver threads per Wave 2 recombination.
        #[arg(long, default_value_t = 2)]
        solver_workers: usize,
        /// Maximum elites loaded/retained per puzzle.
        #[arg(long, default_value_t = 8)]
        max_elites: usize,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        /// Optional path to export `submission.csv` after scored LNS.
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Run value-set triple annealing (`triwalk`) and optional `mc_split` crossover over stored archives.
    Triwalk {
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Run over the practice partition (`is_practice = 1`) instead of scored puzzles.
        #[arg(long, default_value_t = false)]
        practice: bool,
        /// Per-puzzle `triwalk` wall-clock time budget in seconds.
        #[arg(long, default_value_t = 0.8)]
        time_limit: f64,
        /// Parallel puzzle worker count.
        #[arg(long, default_value_t = 8)]
        workers: usize,
        /// Maximum elites loaded per puzzle (used for `mc_split`).
        #[arg(long, default_value_t = 8)]
        max_elites: usize,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        /// Initial geometric uphill acceptance probability.
        #[arg(long, default_value_t = 0.02)]
        p_up_start: f64,
        /// Final geometric uphill acceptance probability.
        #[arg(long, default_value_t = 0.0005)]
        p_up_end: f64,
        /// Disable `mc_split` lineage crossover before `triwalk`.
        #[arg(long, default_value_t = false)]
        no_mc_split: bool,
        /// Disable `(2,2)` lateral split and Horner chain deep-rebuild hook during `triwalk`.
        #[arg(long, default_value_t = false)]
        no_deep_rebuild: bool,
        /// Enable CUDA deep-rebuild kernels when compiled with `--features cuda`.
        #[arg(long, default_value_t = false)]
        cuda: bool,
        /// Disable register-aware energy (`reg_cost`) and bottleneck repair during `triwalk`.
        #[arg(long, default_value_t = false)]
        no_reg_aware: bool,
        /// Maximum temporary register overflow above 48 permitted during `triwalk`.
        #[arg(long, default_value_t = 3)]
        max_overflow: usize,
        /// Base penalty weight on `reg_cost` inside `triwalk`.
        #[arg(long, default_value_t = 0.03)]
        lambda_reg: f64,
        /// Skip puzzles with incumbent op count strictly below `min_ops`.
        #[arg(long, default_value_t = 0)]
        min_ops: usize,
        /// Optional path to export `submission.csv` after scored `triwalk`.
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Export the current Best-Known-Program archive to an RFC-4180 submission CSV.
    Export {
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Output CSV path.
        #[arg(long)]
        output: PathBuf,
        /// Export practice puzzles instead of scored puzzles.
        #[arg(long, default_value_t = false)]
        practice: bool,
    },
    /// Calibrate certified Tier A lower bounds and Tier B within-family 10th-percentile floors.
    Calibrate {
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Optional output JSON file storing fitted quantile weights and family operator priors.
        #[arg(long)]
        model_out: Option<PathBuf>,
        /// Worker threads used to analyze puzzle fingerprints.
        #[arg(long, default_value_t = 8)]
        workers: usize,
    },
    /// Run the continuous 3-queue Thompson Sampling campaign over `db`.
    Run {
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
        /// Run over the practice partition (`is_practice = 1`) instead of scored puzzles.
        #[arg(long, default_value_t = false)]
        practice: bool,
        /// Wall-clock campaign budget in hours (ignored if `--seconds` is supplied).
        #[arg(long, default_value_t = 0.25)]
        hours: f64,
        /// Explicit wall-clock campaign budget in seconds overriding `--hours`.
        #[arg(long)]
        seconds: Option<f64>,
        /// Worker threads for fast LNS and construction queues.
        #[arg(long, default_value_t = 6)]
        fast_workers: usize,
        /// Worker threads for heavy CP-SAT / memetic recombination queues.
        #[arg(long, default_value_t = 2)]
        heavy_workers: usize,
        /// Worker threads for the GPU / CPU affine cofactor scan queue (`0` disables queue).
        #[arg(long, default_value_t = 1)]
        gpu_workers: usize,
        /// Internal threads per CP-SAT solve inside heavy workers.
        #[arg(long, default_value_t = 2)]
        solver_workers: usize,
        /// Solver backend (`microlp`, `pumpkin`, `subprocess`, `ortools`).
        #[arg(long, value_enum)]
        backend: Option<CliBackend>,
        /// Command tokens for `--backend subprocess` (whitespace separated).
        #[arg(long, default_value = "/opt/venv/bin/python scripts/solve_exact.py")]
        subprocess_cmd: String,
        /// Maximum archived elites passed to each heavy recombination job.
        #[arg(long, default_value_t = 10)]
        max_elites: usize,
        /// Enable CUDA hardware scanning when compiled with `--features cuda`.
        #[arg(long, default_value_t = false)]
        cuda: bool,
        /// Fraction of `FastCpu` wall-seconds dedicated to new-lineage generation.
        #[arg(long, default_value_t = 0.20)]
        lineage_frac: f64,
        /// Deterministic PRNG seed.
        #[arg(long, default_value_t = 2026)]
        seed: u64,
        /// Rolling CSV export trigger threshold (used only when `--export-interval-secs <= 0`).
        #[arg(long, default_value_t = 5)]
        export_every_saved: usize,
        /// Background rolling CSV export timer interval in seconds (`<= 0` disables background timer).
        #[arg(long, default_value_t = 120.0)]
        export_interval_secs: f64,
        /// Path to `puzzles.csv` enabling external verifier checks on rolling exports.
        #[arg(long)]
        puzzles: Option<PathBuf>,
        /// Path to atomically maintained `submission.csv` output.
        #[arg(long)]
        export: Option<PathBuf>,
        /// Optional standalone `slpebble-verify` executable gating rolling exports.
        #[arg(long)]
        verify_bin: Option<PathBuf>,
        /// Optional project-local Python executable gating rolling exports.
        #[arg(long)]
        verify_python: Option<PathBuf>,
        /// Optional pure-Python verifier script paired with `--verify-python`.
        #[arg(long)]
        verify_script: Option<PathBuf>,
        /// Optional sentinel file path triggering graceful checkpoint shutdown when created.
        #[arg(long)]
        stop_file: Option<PathBuf>,
        /// Optional JSON path for periodic and final campaign telemetry snapshots.
        #[arg(long)]
        telemetry: Option<PathBuf>,
    },
    /// Print summary statistics from the SQLite BKP store.
    Stats {
        /// SQLite WAL database path.
        #[arg(long)]
        db: PathBuf,
    },
}

fn resolve_backend(backend: Option<CliBackend>, subprocess_cmd: &str) -> BackendChoice {
    match backend {
        Some(CliBackend::Microlp) => BackendChoice::Microlp,
        Some(CliBackend::Pumpkin) => BackendChoice::Pumpkin,
        Some(CliBackend::Subprocess) => BackendChoice::Subprocess(
            subprocess_cmd
                .split_whitespace()
                .map(str::to_owned)
                .collect(),
        ),
        Some(CliBackend::Ortools) => BackendChoice::OrTools,
        None => {
            if ortools_enabled() {
                BackendChoice::OrTools
            } else {
                BackendChoice::Microlp
            }
        }
    }
}

fn main() -> Result<()> {
    let _ = core_layer();
    let cli = Cli::parse();
    match cli.command {
        Commands::LiftBaseline {
            puzzles,
            practice,
            sample,
            db,
            export,
        } => {
            let summary = lift_baseline_into_store(&puzzles, practice.as_deref(), &sample, &db)?;
            println!(
                "LIFT_SUMMARY puzzles={} raw_total={} lifted_total={} saved={} improved_puzzles={} tier1a_feasible={} elapsed_sec={:.2}",
                summary.puzzles,
                summary.raw_total_ops,
                summary.lifted_total_ops,
                summary
                    .raw_total_ops
                    .saturating_sub(summary.lifted_total_ops),
                summary.improved_puzzles,
                summary.tier1a_feasible,
                summary.elapsed_sec
            );
            if let Some(out_path) = export {
                let store = Store::open(&db)?;
                let exp = store.export_submission_csv(&out_path, false)?;
                println!(
                    "EXPORTED rows={} total_ops={} max_cell_bytes={} path={}",
                    exp.rows,
                    exp.total_ops,
                    exp.max_cell_bytes,
                    out_path.display()
                );
            }
        }
        Commands::Construct {
            puzzles,
            db,
            seed,
            beam_restarts,
            export,
        } => {
            let ccfg = ConstructConfig {
                seed,
                beam_restarts: beam_restarts.max(1),
                ..ConstructConfig::default()
            };
            let summary = construct_scored_into_store_with(&puzzles, &db, &ccfg)?;
            println!(
                "CONSTRUCT_SUMMARY puzzles={} newly_promoted={} certified_tiny={} portfolio_sum={} store_total_ops={} elites_pruned={} max_peak={} elapsed_sec={:.2}",
                summary.puzzles,
                summary.newly_promoted,
                summary.certified_tiny,
                summary.construct_portfolio_sum,
                summary.store_total_ops,
                summary.elites_pruned,
                summary.max_peak_regs,
                summary.elapsed_sec
            );
            if let Some(out_path) = export {
                let store = Store::open(&db)?;
                let exp = store.export_submission_csv(&out_path, false)?;
                println!(
                    "EXPORTED rows={} total_ops={} max_cell_bytes={} path={}",
                    exp.rows,
                    exp.total_ops,
                    exp.max_cell_bytes,
                    out_path.display()
                );
            }
        }
        Commands::BenchPractice {
            practice,
            db,
            seed,
            beam_restarts,
        } => {
            let ccfg = ConstructConfig {
                seed,
                beam_restarts: beam_restarts.max(1),
                ..ConstructConfig::default()
            };
            let summary = benchmark_practice_with(&practice, db.as_deref(), &ccfg)?;
            println!(
                "PRACTICE_SCORECARD puzzles={} hard_lb={} baseline_total={} construct_total={} tiny_certified={}/{} elapsed_sec={:.2}",
                summary.total_puzzles,
                summary.total_hard_lb,
                summary.baseline_total_ops,
                summary.construct_total_ops,
                summary.tiny_certified_optimal,
                summary.tiny_total,
                summary.elapsed_sec
            );
            println!(
                "family,tier,count,hard_lb,baseline_ops,construct_ops,gap_to_lb,max_peak,certified"
            );
            for ((fam, tier), cell) in &summary.by_family_tier {
                println!(
                    "{},{},{},{},{},{},{},{},{}",
                    fam,
                    tier,
                    cell.count,
                    cell.hard_lb_sum,
                    cell.baseline_ops_sum,
                    cell.construct_ops_sum,
                    cell.construct_ops_sum.saturating_sub(cell.hard_lb_sum),
                    cell.max_peak_regs,
                    cell.certified_optimal_count
                );
            }
        }
        Commands::Recombine {
            db,
            practice,
            backend,
            subprocess_cmd,
            time_limit,
            workers,
            solver_workers,
            max_elites,
            export,
        } => {
            let chosen = resolve_backend(backend, &subprocess_cmd);
            let cfg = RecombinePartitionConfig {
                practice,
                backend: chosen,
                time_limit_secs: time_limit,
                workers,
                solver_workers,
                max_elites,
            };
            let summary = recombine_store_partition(&db, &cfg)?;
            let win_pct = if summary.multi_cand_non_tiny > 0 {
                100.0 * (summary.multi_cand_non_tiny_wins as f64)
                    / (summary.multi_cand_non_tiny as f64)
            } else {
                0.0
            };
            let avg_nodes = if summary.puzzles > 0 {
                (summary.total_hg_nodes as f64) / (summary.puzzles as f64)
            } else {
                0.0
            };
            let avg_edges = if summary.puzzles > 0 {
                (summary.total_hg_edges as f64) / (summary.puzzles as f64)
            } else {
                0.0
            };
            println!(
                "RECOMBINE_SUMMARY puzzles={} multi_cand={} multi_cand_wins={} multi_cand_non_tiny={} wins={} win_rate_pct={:.2} total_wins={} stage1_wins={} stage2_wins={} cluster_wins={} cycle_exhausted={} avg_nodes={:.1} avg_edges={:.1} before={} after={} saved={} hard_lb={} max_peak={} elapsed_sec={:.2}",
                summary.puzzles,
                summary.multi_cand,
                summary.multi_cand_wins,
                summary.multi_cand_non_tiny,
                summary.multi_cand_non_tiny_wins,
                win_pct,
                summary.total_wins,
                summary.stage1_wins,
                summary.stage2_wins,
                summary.stage3_wins,
                summary.cycle_exhausted,
                avg_nodes,
                avg_edges,
                summary.before_total_ops,
                summary.after_total_ops,
                summary
                    .before_total_ops
                    .saturating_sub(summary.after_total_ops),
                summary.total_hard_lb,
                summary.max_peak_regs,
                summary.elapsed_sec
            );
            if practice {
                println!(
                    "family,tier,count,multi_cand,wins,win_pct,hard_lb,before_ops,after_ops,saved,max_peak"
                );
                for ((fam, tier), cell) in &summary.by_family_tier {
                    let pct = if cell.multi_cand_count > 0 {
                        100.0 * (cell.wins as f64) / (cell.multi_cand_count as f64)
                    } else {
                        0.0
                    };
                    println!(
                        "{},{},{},{},{},{:.2},{},{},{},{},{}",
                        fam,
                        tier,
                        cell.count,
                        cell.multi_cand_count,
                        cell.wins,
                        pct,
                        cell.hard_lb_sum,
                        cell.before_ops_sum,
                        cell.after_ops_sum,
                        cell.before_ops_sum.saturating_sub(cell.after_ops_sum),
                        cell.max_peak_regs
                    );
                }
            }
            if let Some(out_path) = export {
                let store = Store::open(&db)?;
                let exp = store.export_submission_csv(&out_path, practice)?;
                println!(
                    "EXPORTED rows={} total_ops={} max_cell_bytes={} path={}",
                    exp.rows,
                    exp.total_ops,
                    exp.max_cell_bytes,
                    out_path.display()
                );
            }
        }
        Commands::Lns {
            db,
            practice,
            time_limit,
            recombine_time,
            backend,
            subprocess_cmd,
            workers,
            solver_workers,
            max_elites,
            seed,
            export,
        } => {
            let chosen = resolve_backend(backend, &subprocess_cmd);
            let cfg = LnsPartitionConfig {
                practice,
                lns_time_secs: time_limit,
                recombine_time_secs: recombine_time,
                backend: chosen,
                workers,
                solver_workers,
                max_elites,
                seed,
            };
            let summary = lns_store_partition(&db, &cfg)?;
            println!(
                "LNS_SUMMARY puzzles={} non_tiny={} wins={} cone_wins={} hub_wins={} window_wins={} egraph_wins={} prune_wins={} recombine_wins={} bridges_added={} elites_added={} moves={}/{} before={} after={} saved={} hard_lb={} max_peak={} elapsed_sec={:.2}",
                summary.puzzles,
                summary.non_tiny_puzzles,
                summary.wins,
                summary.op_wins[0],
                summary.op_wins[1],
                summary.op_wins[2],
                summary.op_wins[3],
                summary.op_wins[4],
                summary.recombine_wins,
                summary.bridges_inserted,
                summary.elites_inserted,
                summary.moves_accepted,
                summary.moves_attempted,
                summary.before_total_ops,
                summary.after_total_ops,
                summary
                    .before_total_ops
                    .saturating_sub(summary.after_total_ops),
                summary.total_hard_lb,
                summary.max_peak_regs,
                summary.elapsed_sec
            );
            if practice {
                println!(
                    "family,tier,count,wins,win_pct,hard_lb,before_ops,after_ops,saved,max_peak"
                );
                for ((fam, tier), cell) in &summary.by_family_tier {
                    let pct = if cell.count > 0 {
                        100.0 * (cell.wins as f64) / (cell.count as f64)
                    } else {
                        0.0
                    };
                    println!(
                        "{},{},{},{},{:.2},{},{},{},{},{}",
                        fam,
                        tier,
                        cell.count,
                        cell.wins,
                        pct,
                        cell.hard_lb_sum,
                        cell.before_ops_sum,
                        cell.after_ops_sum,
                        cell.before_ops_sum.saturating_sub(cell.after_ops_sum),
                        cell.max_peak_regs
                    );
                }
            }
            if let Some(out_path) = export {
                let store = Store::open(&db)?;
                let exp = store.export_submission_csv(&out_path, practice)?;
                println!(
                    "EXPORTED rows={} total_ops={} max_cell_bytes={} path={}",
                    exp.rows,
                    exp.total_ops,
                    exp.max_cell_bytes,
                    out_path.display()
                );
            }
        }
        Commands::Triwalk {
            db,
            practice,
            time_limit,
            workers,
            max_elites,
            seed,
            p_up_start,
            p_up_end,
            no_mc_split,
            no_deep_rebuild,
            cuda,
            no_reg_aware,
            max_overflow,
            lambda_reg,
            min_ops,
            export,
        } => {
            let cfg = TriwalkPartitionConfig {
                practice,
                time_limit_secs: time_limit,
                workers,
                max_elites,
                seed,
                p_up_start,
                p_up_end,
                enable_mc_split: !no_mc_split,
                enable_deep_rebuild: !no_deep_rebuild,
                use_cuda: cuda,
                reg_aware: !no_reg_aware,
                max_overflow,
                lambda_reg,
                min_ops,
            };
            let summary = triwalk_store_partition(&db, &cfg)?;
            println!(
                "TRIWALK_SUMMARY puzzles={} active={} wins={} mc_split_wins={} elites_added={} steps={} accepted={} uphill={} sched_lt150={}/{} sched_ge150={}/{} excursions={} repairs={} tier2b_rescues={} before={} after={} saved={} hard_lb={} max_peak={} elapsed_sec={:.2}",
                summary.puzzles,
                summary.active_puzzles,
                summary.wins,
                summary.mc_split_wins,
                summary.elites_inserted,
                summary.steps_attempted,
                summary.moves_accepted,
                summary.uphill_accepted,
                summary.feasible_lt150,
                summary.checks_lt150,
                summary.feasible_ge150,
                summary.checks_ge150,
                summary.overflow_excursions,
                summary.overflow_repairs,
                summary.tier2b_rescues,
                summary.before_total_ops,
                summary.after_total_ops,
                summary
                    .before_total_ops
                    .saturating_sub(summary.after_total_ops),
                summary.total_hard_lb,
                summary.max_peak_regs,
                summary.elapsed_sec
            );
            if practice {
                println!(
                    "family,tier,count,wins,win_pct,hard_lb,before_ops,after_ops,saved,max_peak"
                );
                for ((fam, tier), cell) in &summary.by_family_tier {
                    let pct = if cell.count > 0 {
                        100.0 * (cell.wins as f64) / (cell.count as f64)
                    } else {
                        0.0
                    };
                    println!(
                        "{},{},{},{},{:.2},{},{},{},{},{}",
                        fam,
                        tier,
                        cell.count,
                        cell.wins,
                        pct,
                        cell.hard_lb_sum,
                        cell.before_ops_sum,
                        cell.after_ops_sum,
                        cell.before_ops_sum.saturating_sub(cell.after_ops_sum),
                        cell.max_peak_regs
                    );
                }
            }
            if let Some(out_path) = export {
                let store = Store::open(&db)?;
                let exp = store.export_submission_csv(&out_path, practice)?;
                println!(
                    "EXPORTED rows={} total_ops={} max_cell_bytes={} path={}",
                    exp.rows,
                    exp.total_ops,
                    exp.max_cell_bytes,
                    out_path.display()
                );
            }
        }
        Commands::Export {
            db,
            output,
            practice,
        } => {
            let store = Store::open(&db)?;
            let exp = store.export_submission_csv(&output, practice)?;
            println!(
                "EXPORTED rows={} total_ops={} max_cell_bytes={} path={}",
                exp.rows,
                exp.total_ops,
                exp.max_cell_bytes,
                output.display()
            );
        }
        Commands::Calibrate {
            db,
            model_out,
            workers,
        } => {
            let summary = calibrate_store(&db, model_out.as_deref(), workers)?;
            println!(
                "CALIBRATE_SUMMARY total_puzzles={} practice_fit={} scored_hard_lb={} scored_ach_floor={:.1}",
                summary.total_puzzles,
                summary.practice_puzzles,
                summary.scored_hard_lb_sum,
                summary.scored_ach_floor_sum
            );
        }
        Commands::Run {
            db,
            practice,
            hours,
            seconds,
            fast_workers,
            heavy_workers,
            gpu_workers,
            solver_workers,
            backend,
            subprocess_cmd,
            max_elites,
            cuda,
            lineage_frac,
            seed,
            export_every_saved,
            export_interval_secs,
            puzzles,
            export,
            verify_bin,
            verify_python,
            verify_script,
            stop_file,
            telemetry,
        } => {
            let _ = tracing_subscriber::fmt()
                .with_env_filter(
                    tracing_subscriber::EnvFilter::try_from_default_env()
                        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
                )
                .with_writer(std::io::stderr)
                .try_init();
            let chosen = resolve_backend(backend, &subprocess_cmd);
            let duration_secs = seconds.unwrap_or_else(|| (hours * 3600.0).max(1.0));
            let cfg = CampaignConfig {
                practice,
                duration_secs,
                fast_workers,
                heavy_workers,
                gpu_workers,
                solver_workers,
                backend: chosen,
                max_elites,
                use_cuda: cuda,
                lineage_frac,
                seed,
                export_every_saved,
                export_interval_secs,
                puzzles_csv: puzzles,
                export_path: export,
                verify_bin,
                verify_python,
                verify_script,
                stop_file,
                telemetry_path: telemetry,
                ..CampaignConfig::default()
            };
            let summary = run_campaign(&db, &cfg)?;
            println!(
                "CAMPAIGN_SUMMARY puzzles={} initial_total={} final_total={} saved={} hard_lb={} ach_floor={:.1} jobs={} improved={} lineage_jobs={} lineage_sec={:.2} elites_added={} bridges_added={} exports={} cuda={} elapsed_sec={:.2}",
                summary.puzzles,
                summary.initial_total_ops,
                summary.final_total_ops,
                summary.ops_saved,
                summary.total_hard_lb,
                summary.total_ach_floor,
                summary.jobs_completed,
                summary.jobs_improved,
                summary.lineage_jobs,
                summary.lineage_wall_secs,
                summary.elites_added,
                summary.bridges_added,
                summary.exports_completed,
                summary.cuda_active,
                summary.elapsed_sec
            );
        }
        Commands::Stats { db } => {
            let store = Store::open(&db)?;
            let scored = store.stats(Some(false))?;
            let practice = store.stats(Some(true))?;
            println!(
                "SCORED count={} solved={} total_ops={} hard_lb={} max_ops={} max_bytes={} max_peak={}",
                scored.puzzle_count,
                scored.solved_count,
                scored.total_ops,
                scored.total_hard_lb,
                scored.max_ops,
                scored.max_cell_bytes,
                scored.max_peak_regs
            );
            println!(
                "PRACTICE count={} solved={} total_ops={} hard_lb={} max_ops={} max_bytes={} max_peak={}",
                practice.puzzle_count,
                practice.solved_count,
                practice.total_ops,
                practice.total_hard_lb,
                practice.max_ops,
                practice.max_cell_bytes,
                practice.max_peak_regs
            );
        }
    }
    Ok(())
}
