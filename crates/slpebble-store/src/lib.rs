//! Crash-safe SQLite WAL archive, compressed DAG snapshots, and CSV submission exporter.

pub mod codec;

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;

use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use slpebble_core::{CandidateDag, LinearProgram, PracticePuzzle, Puzzle, VerifyError};
use thiserror::Error;

pub use codec::{decode_dag, encode_dag};

const SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS puzzles (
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

CREATE TABLE IF NOT EXISTS bkp (
    puzzle_id TEXT PRIMARY KEY REFERENCES puzzles(id),
    program_json TEXT NOT NULL,
    op_count INTEGER NOT NULL,
    cell_bytes INTEGER NOT NULL,
    peak_regs INTEGER NOT NULL,
    bit_sum INTEGER NOT NULL,
    provenance TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS elite_archive (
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

CREATE INDEX IF NOT EXISTS idx_elite_puzzle ON elite_archive(puzzle_id, op_count);

CREATE TABLE IF NOT EXISTS hypergraph_bridges (
    puzzle_id TEXT NOT NULL REFERENCES puzzles(id),
    op INTEGER NOT NULL,
    left_val INTEGER NOT NULL,
    right_val INTEGER NOT NULL,
    result_val INTEGER NOT NULL,
    provenance TEXT NOT NULL,
    PRIMARY KEY(puzzle_id, op, left_val, right_val, result_val)
);

CREATE TABLE IF NOT EXISTS bandit_stats (
    puzzle_id TEXT NOT NULL REFERENCES puzzles(id),
    arm TEXT NOT NULL,
    alpha REAL NOT NULL,
    beta REAL NOT NULL,
    alpha_floor REAL NOT NULL,
    beta_0 REAL NOT NULL,
    freshness REAL NOT NULL,
    last_spent_quanta REAL NOT NULL,
    operator_version INTEGER NOT NULL,
    PRIMARY KEY(puzzle_id, arm)
);
";

/// Errors raised by SQLite persistence, snapshot compression, or CSV export.
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("verification error: {0}")]
    Verify(#[from] VerifyError),
    #[error("snapshot codec error: {0}")]
    Codec(String),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Summary statistics for stored Best-Known-Program records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveStats {
    /// Total puzzle rows registered in the requested partition.
    pub puzzle_count: usize,
    /// Number of puzzles with at least one verified BKP stored.
    pub solved_count: usize,
    /// Total instruction count across stored BKPs.
    pub total_ops: usize,
    /// Sum of `hard_lb` across all registered puzzles in the partition.
    pub total_hard_lb: usize,
    /// Maximum instruction length among stored BKPs.
    pub max_ops: usize,
    /// Maximum JSON UTF-8 cell byte length among stored BKPs.
    pub max_cell_bytes: usize,
    /// Maximum peak register usage across stored BKPs.
    pub max_peak_regs: u8,
}

/// Summary emitted by [`Store::export_submission_csv`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportSummary {
    /// Number of rows written to disk.
    pub rows: usize,
    /// Total instructions summed across exported rows.
    pub total_ops: usize,
    /// Largest JSON UTF-8 cell byte count exported.
    pub max_cell_bytes: usize,
}

/// SQLite WAL-backed persistence layer for puzzles, BKPs, elite archives, bridges, and bandit state.
pub struct Store {
    conn: Connection,
}

fn unix_epoch_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

impl Store {
    /// Opens or creates a WAL-mode SQLite database at `path` and initializes all tables.
    pub fn open(path: &Path) -> Result<Self, StoreError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        conn.execute_batch(SCHEMA_SQL)?;
        Ok(Self { conn })
    }

    /// Returns a shared reference to the underlying SQLite connection.
    #[must_use]
    pub const fn connection(&self) -> &Connection {
        &self.conn
    }

    /// Registers or updates a scored puzzle specification.
    pub fn upsert_puzzle(&self, puzzle: &Puzzle, hard_lb: usize) -> Result<(), StoreError> {
        puzzle.validate_spec()?;
        let sv_json = serde_json::to_string(&puzzle.starting_values)?;
        let tg_json = serde_json::to_string(&puzzle.targets)?;
        self.conn.execute(
            "INSERT INTO puzzles (
                id, is_practice, family, design_tier,
                starting_values_json, targets_json, value_limit, registers, hard_lb
             ) VALUES (?1, 0, NULL, NULL, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET
                starting_values_json = excluded.starting_values_json,
                targets_json = excluded.targets_json,
                value_limit = excluded.value_limit,
                registers = excluded.registers,
                hard_lb = MAX(puzzles.hard_lb, excluded.hard_lb)",
            params![
                puzzle.id,
                sv_json,
                tg_json,
                puzzle.value_limit.cast_signed(),
                i64::from(puzzle.registers),
                i64::try_from(hard_lb).unwrap_or(i64::MAX),
            ],
        )?;
        Ok(())
    }

    /// Registers or updates a labeled practice puzzle specification.
    pub fn upsert_practice_puzzle(&self, pp: &PracticePuzzle) -> Result<(), StoreError> {
        pp.puzzle.validate_spec()?;
        let sv_json = serde_json::to_string(&pp.puzzle.starting_values)?;
        let tg_json = serde_json::to_string(&pp.puzzle.targets)?;
        self.conn.execute(
            "INSERT INTO puzzles (
                id, is_practice, family, design_tier,
                starting_values_json, targets_json, value_limit, registers, hard_lb
             ) VALUES (?1, 1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(id) DO UPDATE SET
                family = excluded.family,
                design_tier = excluded.design_tier,
                starting_values_json = excluded.starting_values_json,
                targets_json = excluded.targets_json,
                value_limit = excluded.value_limit,
                registers = excluded.registers,
                hard_lb = MAX(puzzles.hard_lb, excluded.hard_lb)",
            params![
                pp.puzzle.id,
                pp.family.as_str(),
                pp.design_tier.as_str(),
                sv_json,
                tg_json,
                pp.puzzle.value_limit.cast_signed(),
                i64::from(pp.puzzle.registers),
                i64::try_from(pp.lower_bound).unwrap_or(i64::MAX),
            ],
        )?;
        Ok(())
    }

    /// Verifies `cand` against `puzzle` and atomically promotes it if strictly better than the stored BKP.
    ///
    /// Tie-breaks strictly equal instruction counts by lower `peak_regs` and lower `bit_sum`.
    pub fn promote_bkp(
        &mut self,
        puzzle: &Puzzle,
        cand: &CandidateDag,
    ) -> Result<bool, StoreError> {
        slpebble_core::verify_program(puzzle, &cand.program)?;
        let json = cand.program.to_json_string()?;
        let new_ops = i64::try_from(cand.program.len()).unwrap_or(i64::MAX);
        let new_bytes = i64::try_from(json.len()).unwrap_or(i64::MAX);
        let new_peak = i64::from(cand.peak_regs);
        let new_bits = cand.dag.bit_sum().cast_signed();
        let now = unix_epoch_secs();

        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let current: Option<(i64, i64, i64)> = tx
            .query_row(
                "SELECT op_count, peak_regs, bit_sum FROM bkp WHERE puzzle_id = ?1",
                params![puzzle.id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?;

        let should_update = match current {
            None => true,
            Some((old_ops, old_peak, old_bits)) => {
                (new_ops, new_peak, new_bits) < (old_ops, old_peak, old_bits)
            }
        };

        if should_update {
            tx.execute(
                "INSERT INTO bkp (
                    puzzle_id, program_json, op_count, cell_bytes,
                    peak_regs, bit_sum, provenance, updated_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(puzzle_id) DO UPDATE SET
                    program_json = excluded.program_json,
                    op_count = excluded.op_count,
                    cell_bytes = excluded.cell_bytes,
                    peak_regs = excluded.peak_regs,
                    bit_sum = excluded.bit_sum,
                    provenance = excluded.provenance,
                    updated_at = excluded.updated_at",
                params![
                    puzzle.id,
                    json,
                    new_ops,
                    new_bytes,
                    new_peak,
                    new_bits,
                    cand.provenance,
                    now,
                ],
            )?;
        }
        tx.commit()?;
        Ok(should_update)
    }

    /// Compresses and inserts a `CandidateDag` snapshot into `elite_archive`, deduplicating by `edge_hash`.
    pub fn insert_elite(
        &self,
        puzzle_id: &str,
        cand: &CandidateDag,
        cone_costs_json: Option<&str>,
    ) -> Result<bool, StoreError> {
        let blob = encode_dag(&cand.dag)?;
        let now = unix_epoch_secs();
        let inserted = self.conn.execute(
            "INSERT OR IGNORE INTO elite_archive (
                puzzle_id, edge_hash, value_hash, op_count, peak_regs,
                bit_sum, provenance, dag_rkyv_zstd, cone_costs_json, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                puzzle_id,
                cand.dag.edge_hash.cast_signed(),
                cand.dag.value_hash.cast_signed(),
                i64::try_from(cand.dag.op_count()).unwrap_or(i64::MAX),
                i64::from(cand.peak_regs),
                cand.dag.bit_sum().cast_signed(),
                cand.provenance,
                blob,
                cone_costs_json,
                now,
            ],
        )?;
        Ok(inserted > 0)
    }

    /// Loads the stored BKP program and metrics for `puzzle_id`.
    pub fn load_bkp(&self, puzzle_id: &str) -> Result<Option<(LinearProgram, u8)>, StoreError> {
        let row: Option<(String, i64)> = self
            .conn
            .query_row(
                "SELECT program_json, peak_regs FROM bkp WHERE puzzle_id = ?1",
                params![puzzle_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        match row {
            None => Ok(None),
            Some((json, peak)) => {
                let prog = LinearProgram::from_json_str(&json)?;
                Ok(Some((prog, u8::try_from(peak).unwrap_or(u8::MAX))))
            }
        }
    }

    /// Computes aggregate statistics for stored BKPs (`is_practice = Some(true|false)` or all).
    pub fn stats(&self, is_practice: Option<bool>) -> Result<ArchiveStats, StoreError> {
        let filter = match is_practice {
            None => "",
            Some(true) => " WHERE p.is_practice = 1",
            Some(false) => " WHERE p.is_practice = 0",
        };
        let sql = format!(
            "SELECT
                COUNT(p.id),
                COUNT(b.puzzle_id),
                COALESCE(SUM(b.op_count), 0),
                COALESCE(SUM(p.hard_lb), 0),
                COALESCE(MAX(b.op_count), 0),
                COALESCE(MAX(b.cell_bytes), 0),
                COALESCE(MAX(b.peak_regs), 0)
             FROM puzzles p
             LEFT JOIN bkp b ON b.puzzle_id = p.id{filter}"
        );
        let row = self.conn.query_row(&sql, [], |r| {
            let as_usize = |v: i64| usize::try_from(v).unwrap_or(0);
            Ok(ArchiveStats {
                puzzle_count: as_usize(r.get::<_, i64>(0)?),
                solved_count: as_usize(r.get::<_, i64>(1)?),
                total_ops: as_usize(r.get::<_, i64>(2)?),
                total_hard_lb: as_usize(r.get::<_, i64>(3)?),
                max_ops: as_usize(r.get::<_, i64>(4)?),
                max_cell_bytes: as_usize(r.get::<_, i64>(5)?),
                max_peak_regs: u8::try_from(r.get::<_, i64>(6)?).unwrap_or(0),
            })
        })?;
        Ok(row)
    }

    /// Atomically exports all BKP programs in the requested partition to an RFC-4180 CSV file.
    pub fn export_submission_csv(
        &self,
        out_path: &Path,
        is_practice: bool,
    ) -> Result<ExportSummary, StoreError> {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = out_path.with_extension("csv.tmp");
        let mut stmt = self.conn.prepare(
            "SELECT b.puzzle_id, b.program_json, b.op_count, b.cell_bytes
             FROM bkp b
             JOIN puzzles p ON p.id = b.puzzle_id
             WHERE p.is_practice = ?1
             ORDER BY b.puzzle_id ASC",
        )?;
        let rows = stmt.query_map(params![i64::from(is_practice)], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                usize::try_from(r.get::<_, i64>(2)?).unwrap_or(0),
                usize::try_from(r.get::<_, i64>(3)?).unwrap_or(0),
            ))
        })?;

        let file = File::create(&tmp_path)?;
        let mut writer = csv::Writer::from_writer(BufWriter::new(file));
        writer.write_record(["id", "program"])?;

        let mut count = 0usize;
        let mut total_ops = 0usize;
        let mut max_cell_bytes = 0usize;

        for item in rows {
            let (id, prog_json, ops, bytes) = item?;
            writer.write_record([&id, &prog_json])?;
            count += 1;
            total_ops += ops;
            max_cell_bytes = max_cell_bytes.max(bytes);
        }
        writer.flush()?;
        drop(writer);
        fs::rename(&tmp_path, out_path)?;

        Ok(ExportSummary {
            rows: count,
            total_ops,
            max_cell_bytes,
        })
    }
}
