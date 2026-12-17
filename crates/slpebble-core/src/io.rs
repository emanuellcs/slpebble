//! CSV dataset loaders and RFC-4180 submission writer helpers.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use hashbrown::HashSet;
use serde::Deserialize;

use crate::types::{DesignTier, Family, LinearProgram, PracticePuzzle, Puzzle, VerifyError};

#[derive(Deserialize)]
struct RawPuzzleRow {
    id: String,
    starting_values: String,
    targets: String,
    value_limit: u64,
    registers: u8,
}

#[derive(Deserialize)]
struct RawPracticeRow {
    id: String,
    starting_values: String,
    targets: String,
    value_limit: u64,
    registers: u8,
    family: Family,
    design_tier: DesignTier,
    lower_bound: usize,
}

#[derive(Deserialize)]
struct RawSubmissionRow {
    id: String,
    program: String,
}

fn parse_puzzle_fields(
    id: String,
    starting_values_json: &str,
    targets_json: &str,
    value_limit: u64,
    registers: u8,
) -> Result<Puzzle, VerifyError> {
    let starting_values: Vec<u64> = serde_json::from_str(starting_values_json)
        .map_err(|e| VerifyError::InvalidPuzzleSpec(format!("{id} starting_values: {e}")))?;
    let targets: Vec<u64> = serde_json::from_str(targets_json)
        .map_err(|e| VerifyError::InvalidPuzzleSpec(format!("{id} targets: {e}")))?;
    let puzzle = Puzzle {
        id,
        starting_values,
        targets,
        value_limit,
        registers,
    };
    puzzle.validate_spec()?;
    Ok(puzzle)
}

/// Loads `puzzles.csv` (`id`, `starting_values`, `targets`, `value_limit`, `registers`).
pub fn load_puzzles_csv(path: &Path) -> Result<Vec<Puzzle>, VerifyError> {
    let file = File::open(path)?;
    let mut reader = csv::Reader::from_reader(BufReader::new(file));
    let mut seen_ids = HashSet::new();
    let mut out = Vec::new();
    for rec in reader.deserialize::<RawPuzzleRow>() {
        let row = rec?;
        if !seen_ids.insert(row.id.clone()) {
            return Err(VerifyError::InvalidPuzzleSpec(format!(
                "duplicate puzzle id: {}",
                row.id
            )));
        }
        out.push(parse_puzzle_fields(
            row.id,
            &row.starting_values,
            &row.targets,
            row.value_limit,
            row.registers,
        )?);
    }
    Ok(out)
}

/// Loads `practice_puzzles.csv` with `family`, `design_tier`, and `lower_bound` columns.
pub fn load_practice_puzzles_csv(path: &Path) -> Result<Vec<PracticePuzzle>, VerifyError> {
    let file = File::open(path)?;
    let mut reader = csv::Reader::from_reader(BufReader::new(file));
    let mut seen_ids = HashSet::new();
    let mut out = Vec::new();
    for rec in reader.deserialize::<RawPracticeRow>() {
        let row = rec?;
        if !seen_ids.insert(row.id.clone()) {
            return Err(VerifyError::InvalidPuzzleSpec(format!(
                "duplicate puzzle id: {}",
                row.id
            )));
        }
        let puzzle = parse_puzzle_fields(
            row.id,
            &row.starting_values,
            &row.targets,
            row.value_limit,
            row.registers,
        )?;
        out.push(PracticePuzzle {
            puzzle,
            family: row.family,
            design_tier: row.design_tier,
            lower_bound: row.lower_bound,
        });
    }
    Ok(out)
}

/// Loads a two-column submission CSV (`id,program`).
pub fn load_submission_csv(path: &Path) -> Result<Vec<(String, LinearProgram)>, VerifyError> {
    let file = File::open(path)?;
    let mut reader = csv::Reader::from_reader(BufReader::new(file));
    let mut out = Vec::new();
    for rec in reader.deserialize::<RawSubmissionRow>() {
        let row = rec?;
        let program = LinearProgram::from_json_str(&row.program)?;
        out.push((row.id, program));
    }
    Ok(out)
}
