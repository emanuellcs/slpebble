//! `SLPebble` CLI entrypoint (baseline lift, Layer 1 construction, practice scorecard, export, stats).

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use slpebble_orchestrator::{
    benchmark_practice, construct_scored_into_store, core_layer, lift_baseline_into_store,
};
use slpebble_store::Store;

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
