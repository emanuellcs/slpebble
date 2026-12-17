//! `SLPebble` CLI entrypoint (baseline lift, Layer 1 construction, practice scorecard, export, stats).

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use slpebble_cpsat::{BackendChoice, ortools_enabled};
use slpebble_orchestrator::{
    LnsPartitionConfig, RecombinePartitionConfig, benchmark_practice, construct_scored_into_store,
    core_layer, lift_baseline_into_store, lns_store_partition, recombine_store_partition,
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
            export,
        } => {
            let summary = construct_scored_into_store(&puzzles, &db)?;
            println!(
                "CONSTRUCT_SUMMARY puzzles={} newly_promoted={} certified_tiny={} portfolio_sum={} store_total_ops={} max_peak={} elapsed_sec={:.2}",
                summary.puzzles,
                summary.newly_promoted,
                summary.certified_tiny,
                summary.construct_portfolio_sum,
                summary.store_total_ops,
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
        Commands::BenchPractice { practice, db } => {
            let summary = benchmark_practice(&practice, db.as_deref())?;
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
                "RECOMBINE_SUMMARY puzzles={} multi_cand_non_tiny={} wins={} win_rate_pct={:.2} total_wins={} stage1_wins={} stage2_wins={} cluster_wins={} cycle_exhausted={} avg_nodes={:.1} avg_edges={:.1} before={} after={} saved={} hard_lb={} max_peak={} elapsed_sec={:.2}",
                summary.puzzles,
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
