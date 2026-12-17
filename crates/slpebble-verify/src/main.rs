//! Standalone zero-shared-code submission verifier for Santa 2026 - The Elf Calculator.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::Deserialize;
use serde_json::Value;

const REGISTERS: usize = 48;
const MAX_INSTRUCTIONS: usize = 4_096;
const MAX_CELL_BYTES: usize = 131_072;
const MAX_VALUE_LIMIT: u64 = 1_000_000_000_000_000_000;
const EXPECTED_SCORED_ROWS: usize = 1_000;

#[derive(Parser)]
#[command(
    name = "slpebble-verify",
    about = "Zero-trust Santa 2026 submission CSV verifier"
)]
struct Args {
    /// Path to puzzles.csv (or subset puzzle CSV when --allow-subset is set).
    #[arg(long)]
    puzzles: PathBuf,
    /// Path to submission CSV on disk.
    #[arg(long)]
    submission: PathBuf,
    /// Allow non-1000-row puzzle subsets (e.g., `example_0001` or practice tests).
    #[arg(long, default_value_t = false)]
    allow_subset: bool,
}

#[derive(Deserialize)]
struct RawPuzzle {
    id: String,
    starting_values: String,
    targets: String,
    value_limit: u64,
    registers: usize,
}

struct Spec {
    starting_values: Vec<u64>,
    targets: Vec<u64>,
    value_limit: u64,
}

fn load_specs(path: &Path, allow_subset: bool) -> Result<HashMap<String, Spec>> {
    let file = File::open(path).with_context(|| format!("open puzzles {}", path.display()))?;
    let mut reader = csv::Reader::from_reader(BufReader::new(file));
    let mut specs = HashMap::new();
    for rec in reader.deserialize::<RawPuzzle>() {
        let row = rec.context("parse puzzle CSV row")?;
        if row.registers != REGISTERS {
            bail!(
                "puzzle {}: registers={} expected {REGISTERS}",
                row.id,
                row.registers
            );
        }
        if row.value_limit == 0 || row.value_limit > MAX_VALUE_LIMIT {
            bail!("puzzle {}: invalid value_limit {}", row.id, row.value_limit);
        }
        let starting_values: Vec<u64> = serde_json::from_str(&row.starting_values)
            .with_context(|| format!("puzzle {}: parse starting_values", row.id))?;
        let targets: Vec<u64> = serde_json::from_str(&row.targets)
            .with_context(|| format!("puzzle {}: parse targets", row.id))?;
        if starting_values.is_empty() || starting_values.len() > REGISTERS {
            bail!(
                "puzzle {}: invalid starting_values length {}",
                row.id,
                starting_values.len()
            );
        }
        for &sv in &starting_values {
            if sv == 0 || sv > row.value_limit {
                bail!(
                    "puzzle {}: starting value {sv} out of 1..={}",
                    row.id,
                    row.value_limit
                );
            }
        }
        for &tg in &targets {
            if tg == 0 || tg > row.value_limit {
                bail!(
                    "puzzle {}: target {tg} out of 1..={}",
                    row.id,
                    row.value_limit
                );
            }
        }
        if specs
            .insert(
                row.id.clone(),
                Spec {
                    starting_values,
                    targets,
                    value_limit: row.value_limit,
                },
            )
            .is_some()
        {
            bail!("duplicate puzzle id in puzzles CSV: {}", row.id);
        }
    }
    if !allow_subset {
        if specs.len() != EXPECTED_SCORED_ROWS {
            bail!(
                "expected {EXPECTED_SCORED_ROWS} puzzles, found {}",
                specs.len()
            );
        }
        for i in 1..=EXPECTED_SCORED_ROWS {
            let expected_id = format!("scored_{i:04}");
            if !specs.contains_key(&expected_id) {
                bail!("missing expected scored puzzle id: {expected_id}");
            }
        }
    }
    Ok(specs)
}

fn parse_reg(val: &Value, id: &str, step: usize, slot: &str) -> Result<usize> {
    let Some(idx) = val.as_u64() else {
        bail!("{id} step {step}: {slot} register is not a non-negative integer");
    };
    if idx >= REGISTERS as u64 {
        bail!("{id} step {step}: {slot} register {idx} >= {REGISTERS}");
    }
    Ok(idx as usize)
}

fn replay_cell(id: &str, spec: &Spec, cell: &str) -> Result<(usize, usize)> {
    let bytes = cell.len();
    if bytes > MAX_CELL_BYTES {
        bail!("{id}: cell size {bytes} exceeds {MAX_CELL_BYTES} bytes");
    }
    let root: Value = serde_json::from_str(cell).with_context(|| format!("{id}: invalid JSON"))?;
    let Some(arr) = root.as_array() else {
        bail!("{id}: program JSON root is not an array");
    };
    if arr.len() > MAX_INSTRUCTIONS {
        bail!("{id}: length {} exceeds {MAX_INSTRUCTIONS}", arr.len());
    }

    let mut regs: [Option<u128>; REGISTERS] = [None; REGISTERS];
    let mut covered: HashSet<u128> = HashSet::new();
    for (idx, &v) in spec.starting_values.iter().enumerate() {
        let vu = u128::from(v);
        regs[idx] = Some(vu);
        covered.insert(vu);
    }

    let limit = u128::from(spec.value_limit);
    for (step, item) in arr.iter().enumerate() {
        let Some(inst) = item.as_array() else {
            bail!("{id} step {step}: instruction is not an array");
        };
        if inst.len() != 4 {
            bail!("{id} step {step}: expected 4 elements, got {}", inst.len());
        }
        let Some(op) = inst[0].as_str() else {
            bail!("{id} step {step}: operator is not a string");
        };
        let ra = parse_reg(&inst[1], id, step, "src_a")?;
        let rb = parse_reg(&inst[2], id, step, "src_b")?;
        let rd = parse_reg(&inst[3], id, step, "dst")?;

        let a = regs[ra].with_context(|| format!("{id} step {step}: undefined reg {ra}"))?;
        let b = regs[rb].with_context(|| format!("{id} step {step}: undefined reg {rb}"))?;

        let result = match op {
            "+" => a.checked_add(b).context("addition overflow")?,
            "-" => {
                if a <= b {
                    bail!("{id} step {step}: illegal subtraction {a} - {b}");
                }
                a - b
            }
            "*" => a.checked_mul(b).context("multiplication overflow")?,
            "/" => {
                if b == 0 || !a.is_multiple_of(b) {
                    bail!("{id} step {step}: non-exact division {a} / {b}");
                }
                a / b
            }
            other => bail!("{id} step {step}: unknown operator '{other}'"),
        };

        if result == 0 || result > limit {
            bail!("{id} step {step}: result {result} violates 1..={limit}");
        }
        regs[rd] = Some(result);
        covered.insert(result);
    }

    for &t in &spec.targets {
        let tu = u128::from(t);
        if !covered.contains(&tu) {
            bail!("{id}: uncovered target {t}");
        }
    }

    Ok((arr.len(), bytes))
}

fn verify_submission(args: &Args) -> Result<()> {
    let specs = load_specs(&args.puzzles, args.allow_subset)?;
    let file = File::open(&args.submission)
        .with_context(|| format!("open submission {}", args.submission.display()))?;
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .from_reader(BufReader::new(file));

    let headers = reader.headers().context("read CSV header")?;
    let cols: Vec<&str> = headers.iter().collect();
    if cols != ["id", "program"] {
        bail!("unexpected CSV header {cols:?}, expected [\"id\", \"program\"]");
    }

    let mut seen_ids: HashSet<String> = HashSet::with_capacity(specs.len());
    let mut lengths: Vec<usize> = Vec::with_capacity(specs.len());
    let mut max_bytes = 0usize;

    for rec in reader.records() {
        let record = rec.context("parse submission CSV record")?;
        if record.len() != 2 {
            bail!("expected 2 CSV columns, got {}", record.len());
        }
        let id = record[0].to_owned();
        let cell = &record[1];
        if !seen_ids.insert(id.clone()) {
            bail!("duplicate submission row id: {id}");
        }
        let spec = specs
            .get(&id)
            .with_context(|| format!("unknown puzzle id in submission: {id}"))?;
        let (len, bytes) = replay_cell(&id, spec, cell)?;
        lengths.push(len);
        max_bytes = max_bytes.max(bytes);
    }

    if seen_ids.len() != specs.len() {
        let missing: Vec<&String> = specs.keys().filter(|k| !seen_ids.contains(*k)).collect();
        bail!(
            "submission row count {} != expected {} (first missing: {:?})",
            seen_ids.len(),
            specs.len(),
            missing.first()
        );
    }

    lengths.sort_unstable();
    let total: usize = lengths.iter().sum();
    let min_len = lengths.first().copied().unwrap_or(0);
    let med_len = lengths.get(lengths.len() / 2).copied().unwrap_or(0);
    let max_len = lengths.last().copied().unwrap_or(0);

    println!(
        "VERIFIED rows={} total_score={} min={} med={} max={} max_cell_bytes={}",
        lengths.len(),
        total,
        min_len,
        med_len,
        max_len,
        max_bytes
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    verify_submission(&args)
}
