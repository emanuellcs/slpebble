//! Crash-safe SQLite WAL archive, compressed DAG snapshots, and CSV submission exporter.

pub mod codec;

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use slpebble_core::{
    CandidateDag, DesignTier, Family, LinearProgram, Op, PracticePuzzle, Puzzle, ValueDag,
    VerifyError,
};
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

CREATE INDEX IF NOT EXISTS idx_elite_puzzle ON elite_archive(puzzle_id, op_count, peak_regs, bit_sum);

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

/// Decoded snapshot loaded from `elite_archive`.
#[derive(Clone, Debug)]
pub struct StoredElite {
    /// Decompressed canonical or multi-instance `ValueDag`.
    pub dag: ValueDag,
    /// Recorded operation count.
    pub op_count: usize,
    /// Recorded peak register usage.
    pub peak_regs: u8,
    /// Intermediate bit sum.
    pub bit_sum: u64,
    /// Discovery operator or seed identifier.
    pub provenance: String,
    /// Value-level Zobrist hash.
    pub value_hash: u64,
    /// Edge-level Zobrist hash.
    pub edge_hash: u64,
}

/// Persisted cross-candidate bridge operation in `hypergraph_bridges`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HypergraphBridge {
    /// Arithmetic operator.
    pub op: Op,
    /// Left input integer value.
    pub left_val: u64,
    /// Right input integer value.
    pub right_val: u64,
    /// Output value.
    pub result_val: u64,
    /// Origin annotation.
    pub provenance: String,
}

/// Persistent discounted Gamma-Poisson bandit state for one `(puzzle_id, arm)` pair.
#[derive(Clone, Debug, PartialEq)]
pub struct BanditArmRow {
    /// Puzzle identifier referencing `puzzles(id)`.
    pub puzzle_id: String,
    /// Arm identifier (`lns_cone`, `recombine`, `affine_scan`, etc.).
    pub arm: String,
    /// Posterior shape parameter (`alpha >= alpha_floor`).
    pub alpha: f64,
    /// Posterior rate parameter (`beta >= beta_0`, scale = `1 / beta`).
    pub beta: f64,
    /// Prior discounted shape floor.
    pub alpha_floor: f64,
    /// Prior discounted rate floor.
    pub beta_0: f64,
    /// Novelty reheating weight in `[0.0, 2.0]`.
    pub freshness: f64,
    /// Logical puzzle work clock when this arm was last run or reheated.
    pub last_spent_quanta: f64,
    /// Schema/operator version for automatic stale-posterior resets.
    pub operator_version: i64,
}

const fn op_to_i64(op: Op) -> i64 {
    match op {
        Op::Add => 0,
        Op::Sub => 1,
        Op::Mul => 2,
        Op::Div => 3,
    }
}

fn i64_to_op(code: i64) -> Option<Op> {
    match code {
        0 => Some(Op::Add),
        1 => Some(Op::Sub),
        2 => Some(Op::Mul),
        3 => Some(Op::Div),
        _ => None,
    }
}

fn parse_family(s: &str) -> Option<Family> {
    match s {
        "independent" => Some(Family::Independent),
        "shared" => Some(Family::Shared),
        "multiplicative" => Some(Family::Multiplicative),
        "mixed" => Some(Family::Mixed),
        "tiny" => Some(Family::Tiny),
        _ => None,
    }
}

fn parse_design_tier(s: &str) -> Option<DesignTier> {
    match s {
        "easy" => Some(DesignTier::Easy),
        "medium" => Some(DesignTier::Medium),
        "hard" => Some(DesignTier::Hard),
        _ => None,
    }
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

const SCHEMA_VERSION: i64 = 1;
static EXPORT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard<'a> {
    path: &'a Path,
    committed: bool,
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(self.path);
        }
    }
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
        let user_version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if user_version < SCHEMA_VERSION {
            conn.execute_batch(
                "BEGIN IMMEDIATE;
                 DROP INDEX IF EXISTS idx_elite_puzzle;
                 CREATE INDEX IF NOT EXISTS idx_elite_puzzle
                     ON elite_archive(puzzle_id, op_count, peak_regs, bit_sum);
                 PRAGMA user_version = 1;
                 COMMIT;",
            )?;
        }
        Ok(Self { conn })
    }

    /// Opens an existing WAL-mode SQLite database read-only without running schema migrations.
    pub fn open_readonly(path: &Path) -> Result<Self, StoreError> {
        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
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
        let new_ops = i64::try_from(cand.program.len()).unwrap_or(i64::MAX);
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
            let json = cand.program.to_json_string()?;
            let new_bytes = i64::try_from(json.len()).unwrap_or(i64::MAX);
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

    /// Compresses and upserts a `CandidateDag` snapshot into `elite_archive`, updating on
    /// `(puzzle_id, edge_hash)` conflicts whenever `(op_count, peak_regs, bit_sum)` strictly improves.
    pub fn insert_elite(
        &self,
        puzzle_id: &str,
        cand: &CandidateDag,
        cone_costs_json: Option<&str>,
    ) -> Result<bool, StoreError> {
        let new_ops = i64::try_from(cand.dag.op_count()).unwrap_or(i64::MAX);
        let new_peak = i64::from(cand.peak_regs);
        let new_bits = cand.dag.bit_sum().cast_signed();
        let edge_h = cand.dag.edge_hash.cast_signed();

        let existing: Option<(i64, i64, i64)> = self
            .conn
            .query_row(
                "SELECT op_count, peak_regs, bit_sum
                 FROM elite_archive
                 WHERE puzzle_id = ?1 AND edge_hash = ?2",
                params![puzzle_id, edge_h],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        if let Some(prev) = existing
            && (new_ops, new_peak, new_bits) >= prev
        {
            return Ok(false);
        }

        let blob = encode_dag(&cand.dag)?;
        let now = unix_epoch_secs();
        let changed = self.conn.execute(
            "INSERT INTO elite_archive (
                puzzle_id, edge_hash, value_hash, op_count, peak_regs,
                bit_sum, provenance, dag_rkyv_zstd, cone_costs_json, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT(puzzle_id, edge_hash) DO UPDATE SET
                value_hash = excluded.value_hash,
                op_count = excluded.op_count,
                peak_regs = excluded.peak_regs,
                bit_sum = excluded.bit_sum,
                provenance = excluded.provenance,
                dag_rkyv_zstd = excluded.dag_rkyv_zstd,
                cone_costs_json = excluded.cone_costs_json,
                created_at = excluded.created_at
             WHERE (excluded.op_count, excluded.peak_regs, excluded.bit_sum)
                 < (elite_archive.op_count, elite_archive.peak_regs, elite_archive.bit_sum)",
            params![
                puzzle_id,
                edge_h,
                cand.dag.value_hash.cast_signed(),
                new_ops,
                new_peak,
                new_bits,
                cand.provenance,
                blob,
                cone_costs_json,
                now,
            ],
        )?;
        Ok(changed > 0)
    }

    /// Prunes stale or dominated rows from `elite_archive`, keeping up to `max_keep_per_puzzle`
    /// best-ranked elites within `floor(bkp_ops * max_ops_ratio) + max_ops_pad` (always retaining
    /// the single best elite when `max_keep_per_puzzle > 0`).
    pub fn prune_elites(
        &mut self,
        puzzle_id: Option<&str>,
        max_keep_per_puzzle: usize,
        max_ops_ratio: f64,
        max_ops_pad: usize,
    ) -> Result<usize, StoreError> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let targets: Vec<(String, Option<i64>)> = if let Some(pid) = puzzle_id {
            let bkp_ops: Option<i64> = tx
                .query_row(
                    "SELECT op_count FROM bkp WHERE puzzle_id = ?1",
                    params![pid],
                    |r| r.get(0),
                )
                .optional()?;
            vec![(pid.to_owned(), bkp_ops)]
        } else {
            let mut stmt = tx.prepare(
                "SELECT DISTINCT e.puzzle_id, b.op_count
                 FROM elite_archive e
                 LEFT JOIN bkp b ON b.puzzle_id = e.puzzle_id
                 ORDER BY e.puzzle_id ASC",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        let mut deleted = 0usize;
        {
            let mut list_stmt = tx.prepare(
                "SELECT id, op_count
                 FROM elite_archive
                 WHERE puzzle_id = ?1
                 ORDER BY op_count ASC, peak_regs ASC, bit_sum ASC, id ASC",
            )?;
            let mut del_stmt = tx.prepare("DELETE FROM elite_archive WHERE id = ?1")?;

            let ratio = if max_ops_ratio.is_finite() {
                max_ops_ratio.max(1.0)
            } else {
                1.0
            };
            for (pid, bkp_ops) in targets {
                let max_allowed = bkp_ops.map_or(usize::MAX, |bo| {
                    let base = usize::try_from(bo).unwrap_or(0) as f64;
                    #[allow(clippy::cast_sign_loss)]
                    let scaled = (base * ratio).floor().max(0.0) as usize;
                    scaled.saturating_add(max_ops_pad)
                });
                let entries: Vec<(i64, usize)> = list_stmt
                    .query_map(params![pid], |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            usize::try_from(r.get::<_, i64>(1)?).unwrap_or(usize::MAX),
                        ))
                    })?
                    .collect::<Result<Vec<_>, _>>()?;

                for (rank, &(row_id, ops)) in entries.iter().enumerate() {
                    let keep_first = rank == 0 && max_keep_per_puzzle > 0;
                    let drop_row =
                        !keep_first && (rank >= max_keep_per_puzzle || ops > max_allowed);
                    if drop_row {
                        deleted += del_stmt.execute(params![row_id])?;
                    }
                }
            }
        }
        tx.commit()?;
        Ok(deleted)
    }

    /// Caps stored `hypergraph_bridges` per puzzle to `max_per_puzzle` rows (retaining largest results).
    pub fn prune_bridges(&mut self, max_per_puzzle: usize) -> Result<usize, StoreError> {
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let deleted = tx.execute(
            "DELETE FROM hypergraph_bridges
             WHERE rowid IN (
                 SELECT rowid FROM (
                     SELECT rowid,
                            ROW_NUMBER() OVER (
                                PARTITION BY puzzle_id
                                ORDER BY result_val DESC, op ASC, left_val ASC, right_val ASC
                            ) AS rn
                     FROM hypergraph_bridges
                 )
                 WHERE rn > ?1
             )",
            params![i64::try_from(max_per_puzzle).unwrap_or(i64::MAX)],
        )?;
        tx.commit()?;
        Ok(deleted)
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
        let mut tmp_os = OsString::from(out_path.as_os_str());
        let seq = EXPORT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        tmp_os.push(format!(".tmp.{}.{seq}", std::process::id()));
        let tmp_path = PathBuf::from(tmp_os);
        let mut tmp_guard = TempFileGuard {
            path: &tmp_path,
            committed: false,
        };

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

        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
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
        let buf = writer
            .into_inner()
            .map_err(csv::IntoInnerError::into_error)?;
        let file = buf
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        file.sync_all()?;
        fs::rename(&tmp_path, out_path)?;
        tmp_guard.committed = true;

        Ok(ExportSummary {
            rows: count,
            total_ops,
            max_cell_bytes,
        })
    }

    /// Loads stored puzzles filtered by `is_practice` (`None` returns all registered puzzles),
    /// paired with their recorded `hard_lb`.
    pub fn load_puzzles(
        &self,
        is_practice: Option<bool>,
    ) -> Result<Vec<(Puzzle, usize)>, StoreError> {
        let filter = match is_practice {
            None => "",
            Some(true) => " WHERE is_practice = 1",
            Some(false) => " WHERE is_practice = 0",
        };
        let sql = format!(
            "SELECT id, starting_values_json, targets_json, value_limit, registers, hard_lb
             FROM puzzles{filter}
             ORDER BY id ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, i64>(5)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (id, sv_json, tg_json, vl, regs, hard_lb) = row?;
            let puzzle = Puzzle {
                id,
                starting_values: serde_json::from_str(&sv_json)?,
                targets: serde_json::from_str(&tg_json)?,
                value_limit: vl.cast_unsigned(),
                registers: u8::try_from(regs).unwrap_or(48),
            };
            out.push((puzzle, usize::try_from(hard_lb).unwrap_or(0)));
        }
        Ok(out)
    }

    /// Loads labeled practice puzzles registered in the database ordered by `id`.
    pub fn load_practice_puzzles(&self) -> Result<Vec<PracticePuzzle>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, family, design_tier, starting_values_json, targets_json,
                    value_limit, registers, hard_lb
             FROM puzzles
             WHERE is_practice = 1
             ORDER BY id ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
                r.get::<_, i64>(7)?,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (id, fam_opt, tier_opt, sv_json, tg_json, vl, regs, hard_lb) = row?;
            let family = fam_opt
                .as_deref()
                .and_then(parse_family)
                .ok_or_else(|| StoreError::Codec(format!("invalid family for puzzle {id}")))?;
            let design_tier = tier_opt
                .as_deref()
                .and_then(parse_design_tier)
                .ok_or_else(|| StoreError::Codec(format!("invalid design_tier for puzzle {id}")))?;
            let puzzle = Puzzle {
                id,
                starting_values: serde_json::from_str(&sv_json)?,
                targets: serde_json::from_str(&tg_json)?,
                value_limit: vl.cast_unsigned(),
                registers: u8::try_from(regs).unwrap_or(48),
            };
            out.push(PracticePuzzle {
                puzzle,
                family,
                design_tier,
                lower_bound: usize::try_from(hard_lb).unwrap_or(0),
            });
        }
        Ok(out)
    }

    /// Loads up to `limit` compressed elite DAGs for `puzzle_id`, ordered best-first.
    pub fn load_elites(
        &self,
        puzzle_id: &str,
        limit: usize,
    ) -> Result<Vec<StoredElite>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT edge_hash, value_hash, op_count, peak_regs, bit_sum, provenance, dag_rkyv_zstd
             FROM elite_archive
             WHERE puzzle_id = ?1
             ORDER BY op_count ASC, peak_regs ASC, bit_sum ASC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(
            params![puzzle_id, i64::try_from(limit).unwrap_or(i64::MAX)],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, Vec<u8>>(6)?,
                ))
            },
        )?;

        let mut out = Vec::new();
        for row in rows {
            let (edge_h, val_h, op_c, peak, bsum, prov, blob) = row?;
            let dag = decode_dag(&blob)?;
            out.push(StoredElite {
                dag,
                op_count: usize::try_from(op_c).unwrap_or(0),
                peak_regs: u8::try_from(peak).unwrap_or(u8::MAX),
                bit_sum: bsum.cast_unsigned(),
                provenance: prov,
                value_hash: val_h.cast_unsigned(),
                edge_hash: edge_h.cast_unsigned(),
            });
        }
        Ok(out)
    }

    /// Inserts bridge hyperedges into `hypergraph_bridges`, ignoring duplicates.
    pub fn insert_bridges(
        &mut self,
        puzzle_id: &str,
        bridges: &[HypergraphBridge],
    ) -> Result<usize, StoreError> {
        if bridges.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut inserted = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO hypergraph_bridges (
                    puzzle_id, op, left_val, right_val, result_val, provenance
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            for b in bridges {
                inserted += stmt.execute(params![
                    puzzle_id,
                    op_to_i64(b.op),
                    b.left_val.cast_signed(),
                    b.right_val.cast_signed(),
                    b.result_val.cast_signed(),
                    b.provenance,
                ])?;
            }
        }
        tx.commit()?;
        Ok(inserted)
    }

    /// Loads stored cross-candidate hypergraph bridges for `puzzle_id`.
    pub fn load_bridges(&self, puzzle_id: &str) -> Result<Vec<HypergraphBridge>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT op, left_val, right_val, result_val, provenance
             FROM hypergraph_bridges
             WHERE puzzle_id = ?1
             ORDER BY result_val ASC, op ASC",
        )?;
        let rows = stmt.query_map(params![puzzle_id], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, i64>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, String>(4)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (op_code, l, r, res, provenance) = row?;
            let op = i64_to_op(op_code)
                .ok_or_else(|| StoreError::Codec(format!("invalid bridge op code {op_code}")))?;
            out.push(HypergraphBridge {
                op,
                left_val: l.cast_unsigned(),
                right_val: r.cast_unsigned(),
                result_val: res.cast_unsigned(),
                provenance,
            });
        }
        Ok(out)
    }

    /// Atomically upserts a batch of bandit arm state rows into `bandit_stats`.
    pub fn upsert_bandit_stats(&mut self, rows: &[BanditArmRow]) -> Result<usize, StoreError> {
        if rows.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut count = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO bandit_stats (
                    puzzle_id, arm, alpha, beta, alpha_floor, beta_0,
                    freshness, last_spent_quanta, operator_version
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(puzzle_id, arm) DO UPDATE SET
                    alpha = excluded.alpha,
                    beta = excluded.beta,
                    alpha_floor = excluded.alpha_floor,
                    beta_0 = excluded.beta_0,
                    freshness = excluded.freshness,
                    last_spent_quanta = excluded.last_spent_quanta,
                    operator_version = excluded.operator_version",
            )?;
            for row in rows {
                count += stmt.execute(params![
                    row.puzzle_id,
                    row.arm,
                    row.alpha,
                    row.beta,
                    row.alpha_floor,
                    row.beta_0,
                    row.freshness,
                    row.last_spent_quanta,
                    row.operator_version,
                ])?;
            }
        }
        tx.commit()?;
        Ok(count)
    }

    /// Loads persisted `bandit_stats` rows filtered optionally by `is_practice`.
    pub fn load_bandit_stats(
        &self,
        is_practice: Option<bool>,
    ) -> Result<Vec<BanditArmRow>, StoreError> {
        let filter = match is_practice {
            None => "",
            Some(true) => " WHERE p.is_practice = 1",
            Some(false) => " WHERE p.is_practice = 0",
        };
        let sql = format!(
            "SELECT b.puzzle_id, b.arm, b.alpha, b.beta, b.alpha_floor, b.beta_0,
                    b.freshness, b.last_spent_quanta, b.operator_version
             FROM bandit_stats b
             JOIN puzzles p ON p.id = b.puzzle_id{filter}
             ORDER BY b.puzzle_id ASC, b.arm ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok(BanditArmRow {
                puzzle_id: r.get(0)?,
                arm: r.get(1)?,
                alpha: r.get(2)?,
                beta: r.get(3)?,
                alpha_floor: r.get(4)?,
                beta_0: r.get(5)?,
                freshness: r.get(6)?,
                last_spent_quanta: r.get(7)?,
                operator_version: r.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Atomically updates certified `hard_lb` (monotonically), calibrated `ach_floor`, and
    /// optional `fingerprint_json` snapshots across puzzles.
    pub fn update_puzzle_bounds(
        &mut self,
        updates: &[(String, usize, f64, Option<String>)],
    ) -> Result<usize, StoreError> {
        if updates.is_empty() {
            return Ok(0);
        }
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        let mut count = 0usize;
        {
            let mut stmt = tx.prepare(
                "UPDATE puzzles
                 SET hard_lb = MAX(hard_lb, ?2),
                     ach_floor = ?3,
                     fingerprint_json = COALESCE(?4, fingerprint_json)
                 WHERE id = ?1",
            )?;
            for (puzzle_id, hard_lb, ach_floor, fp_json) in updates {
                count += stmt.execute(params![
                    puzzle_id,
                    i64::try_from(*hard_lb).unwrap_or(i64::MAX),
                    ach_floor,
                    fp_json,
                ])?;
            }
        }
        tx.commit()?;
        Ok(count)
    }

    /// Loads `(puzzle_id, hard_lb, ach_floor)` tuples ordered by `id`.
    pub fn load_puzzle_bounds(
        &self,
        is_practice: Option<bool>,
    ) -> Result<Vec<(String, usize, Option<f64>)>, StoreError> {
        let filter = match is_practice {
            None => "",
            Some(true) => " WHERE is_practice = 1",
            Some(false) => " WHERE is_practice = 0",
        };
        let sql = format!(
            "SELECT id, hard_lb, ach_floor
             FROM puzzles{filter}
             ORDER BY id ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                usize::try_from(r.get::<_, i64>(1)?).unwrap_or(0),
                r.get::<_, Option<f64>>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Returns `(puzzle_id, elite_count)` across puzzles in the requested partition.
    pub fn count_elites(
        &self,
        is_practice: Option<bool>,
    ) -> Result<Vec<(String, usize)>, StoreError> {
        let filter = match is_practice {
            None => "",
            Some(true) => " WHERE p.is_practice = 1",
            Some(false) => " WHERE p.is_practice = 0",
        };
        let sql = format!(
            "SELECT p.id, COUNT(e.id)
             FROM puzzles p
             LEFT JOIN elite_archive e ON e.puzzle_id = p.id{filter}
             GROUP BY p.id
             ORDER BY p.id ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                usize::try_from(r.get::<_, i64>(1)?).unwrap_or(0),
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Returns `(puzzle_id, bridge_count)` across puzzles in the requested partition.
    pub fn count_bridges(
        &self,
        is_practice: Option<bool>,
    ) -> Result<Vec<(String, usize)>, StoreError> {
        let filter = match is_practice {
            None => "",
            Some(true) => " WHERE p.is_practice = 1",
            Some(false) => " WHERE p.is_practice = 0",
        };
        let sql = format!(
            "SELECT p.id, COUNT(b.puzzle_id)
             FROM puzzles p
             LEFT JOIN hypergraph_bridges b ON b.puzzle_id = p.id{filter}
             GROUP BY p.id
             ORDER BY p.id ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                usize::try_from(r.get::<_, i64>(1)?).unwrap_or(0),
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Loads lightweight BKP metadata `(puzzle_id, op_count, peak_regs, provenance)` ordered by `puzzle_id`.
    pub fn load_bkp_op_counts(
        &self,
        is_practice: Option<bool>,
    ) -> Result<Vec<(String, usize, u8, String)>, StoreError> {
        let filter = match is_practice {
            None => "",
            Some(true) => " WHERE p.is_practice = 1",
            Some(false) => " WHERE p.is_practice = 0",
        };
        let sql = format!(
            "SELECT b.puzzle_id, b.op_count, b.peak_regs, b.provenance
             FROM bkp b
             JOIN puzzles p ON p.id = b.puzzle_id{filter}
             ORDER BY b.puzzle_id ASC"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                usize::try_from(r.get::<_, i64>(1)?).unwrap_or(0),
                u8::try_from(r.get::<_, i64>(2)?).unwrap_or(u8::MAX),
                r.get::<_, String>(3)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Executes SQLite `PRAGMA integrity_check` and returns `"ok"` on healthy databases.
    pub fn integrity_check(&self) -> Result<String, StoreError> {
        let status: String = self
            .conn
            .query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        Ok(status)
    }

    /// Checkpoints and truncates the SQLite WAL file into the main database file.
    pub fn checkpoint_wal(&self) -> Result<(), StoreError> {
        self.conn
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
        Ok(())
    }
}
