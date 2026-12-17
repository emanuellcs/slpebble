//! Fundamental competition data types, typed identifiers, and error contracts.

use core::fmt;

use serde::de::{self, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

/// Maximum number of calculator registers (`0..48`).
pub const MAX_REGS: usize = 48;

/// Maximum legal number of instructions per program.
pub const MAX_INSTRUCTIONS: usize = 4_096;

/// Maximum serialized UTF-8 byte length of a JSON program cell.
pub const MAX_CELL_BYTES: usize = 131_072;

/// Global upper bound on any puzzle's `value_limit`.
pub const MAX_VALUE_LIMIT: u64 = 1_000_000_000_000_000_000;

/// Register index constrained to `0..MAX_REGS`.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub struct Reg(u8);

impl Reg {
    /// Constructs a register index if `idx < MAX_REGS`.
    #[inline]
    pub fn new(idx: u8) -> Result<Self, VerifyError> {
        if usize::from(idx) < MAX_REGS {
            Ok(Self(idx))
        } else {
            Err(VerifyError::RegisterOutOfRange(idx as i64))
        }
    }

    /// Returns the raw zero-based register index (`0..48`).
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns the raw `u8` register index (`0..48`).
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u8 {
        self.0
    }
}

/// SSA Value-DAG node identifier inside a `ValueDag` arena.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
pub struct NodeId(pub u32);

impl NodeId {
    /// Returns the arena vector index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Supported calculator arithmetic operations.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
)]
#[repr(u8)]
pub enum Op {
    /// Positive addition: `a + b <= value_limit`.
    Add = 0,
    /// Positive subtraction: `a > b`, yielding `a - b`.
    Sub = 1,
    /// Bounded multiplication: `(a as u128) * (b as u128) <= value_limit as u128`.
    Mul = 2,
    /// Exact division: `b > 0 && a % b == 0`, yielding `a / b`.
    Div = 3,
}

impl Op {
    /// Returns the competition JSON operator token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
        }
    }

    /// Parses a competition JSON operator token.
    #[inline]
    pub fn parse(token: &str) -> Result<Self, VerifyError> {
        match token {
            "+" => Ok(Self::Add),
            "-" => Ok(Self::Sub),
            "*" => Ok(Self::Mul),
            "/" => Ok(Self::Div),
            _ => Err(VerifyError::InvalidOperator(token.to_owned())),
        }
    }

    /// Returns `true` for commutative operators (`+` and `*`).
    #[inline]
    #[must_use]
    pub const fn is_commutative(self) -> bool {
        matches!(self, Self::Add | Self::Mul)
    }
}

impl Serialize for Op {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for Op {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Self::parse(&s).map_err(de::Error::custom)
    }
}

/// Single register-machine instruction `["op", a, b, dst]`.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Hash, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct Instruction {
    /// Arithmetic operator.
    pub op: Op,
    /// First source register (`0..48`).
    pub a: Reg,
    /// Second source register (`0..48`).
    pub b: Reg,
    /// Destination register (`0..48`).
    pub dst: Reg,
}

impl Instruction {
    /// Creates an instruction from already-validated registers.
    #[inline]
    #[must_use]
    pub const fn new(op: Op, a: Reg, b: Reg, dst: Reg) -> Self {
        Self { op, a, b, dst }
    }
}

impl Serialize for Instruction {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut tup = serializer.serialize_tuple(4)?;
        tup.serialize_element(self.op.as_str())?;
        tup.serialize_element(&self.a.raw())?;
        tup.serialize_element(&self.b.raw())?;
        tup.serialize_element(&self.dst.raw())?;
        tup.end()
    }
}

impl<'de> Deserialize<'de> for Instruction {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InstVisitor;

        impl<'de> Visitor<'de> for InstVisitor {
            type Value = Instruction;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a 4-element instruction array [op, src_a, src_b, dst]")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let op: Op = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let a_raw: i64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let b_raw: i64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(2, &self))?;
                let dst_raw: i64 = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(3, &self))?;
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(de::Error::invalid_length(5, &self));
                }
                let to_reg = |v: i64| -> Result<Reg, A::Error> {
                    u8::try_from(v)
                        .ok()
                        .and_then(|u| Reg::new(u).ok())
                        .ok_or_else(|| de::Error::custom(format!("register out of range: {v}")))
                };
                Ok(Instruction {
                    op,
                    a: to_reg(a_raw)?,
                    b: to_reg(b_raw)?,
                    dst: to_reg(dst_raw)?,
                })
            }
        }

        deserializer.deserialize_seq(InstVisitor)
    }
}

/// Complete linear register program for one puzzle.
#[derive(
    Clone, Debug, Default, PartialEq, Eq, rkyv::Archive, rkyv::Serialize, rkyv::Deserialize,
)]
pub struct LinearProgram {
    /// Ordered instructions executed sequentially.
    pub instructions: Vec<Instruction>,
}

impl LinearProgram {
    /// Constructs a program from a vector of instructions.
    #[must_use]
    pub const fn new(instructions: Vec<Instruction>) -> Self {
        Self { instructions }
    }

    /// Returns instruction count.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.instructions.len()
    }

    /// Returns `true` when the program has zero instructions.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.instructions.is_empty()
    }

    /// Returns exact compact JSON UTF-8 byte length without allocating.
    #[must_use]
    pub fn compact_json_len(&self) -> usize {
        let n = self.instructions.len();
        if n == 0 {
            return 2;
        }
        // Each compact entry is `["op",a,b,d]` (11 bytes when a,b,d < 10), plus commas and `[]`.
        let mut total = 2 + n * 11 + (n - 1);
        for inst in &self.instructions {
            total += usize::from(inst.a.raw() >= 10)
                + usize::from(inst.b.raw() >= 10)
                + usize::from(inst.dst.raw() >= 10);
        }
        total
    }

    /// Serializes to compact competition JSON and checks the 4,096-op and 131,072-byte ceilings.
    pub fn to_json_string(&self) -> Result<String, VerifyError> {
        if self.instructions.len() > MAX_INSTRUCTIONS {
            return Err(VerifyError::TooManyInstructions {
                len: self.instructions.len(),
                limit: MAX_INSTRUCTIONS,
            });
        }
        let json = serde_json::to_string(&self.instructions)
            .map_err(|e| VerifyError::InvalidProgramJson(e.to_string()))?;
        if json.len() > MAX_CELL_BYTES {
            return Err(VerifyError::CellBytesExceeded {
                bytes: json.len(),
                limit: MAX_CELL_BYTES,
            });
        }
        Ok(json)
    }

    /// Parses a serialized JSON cell string, enforcing the 131,072-byte and 4,096-op limits.
    pub fn from_json_str(raw: &str) -> Result<Self, VerifyError> {
        if raw.len() > MAX_CELL_BYTES {
            return Err(VerifyError::CellBytesExceeded {
                bytes: raw.len(),
                limit: MAX_CELL_BYTES,
            });
        }
        let instructions: Vec<Instruction> = serde_json::from_str(raw)
            .map_err(|e| VerifyError::InvalidProgramJson(e.to_string()))?;
        if instructions.len() > MAX_INSTRUCTIONS {
            return Err(VerifyError::TooManyInstructions {
                len: instructions.len(),
                limit: MAX_INSTRUCTIONS,
            });
        }
        Ok(Self { instructions })
    }
}

/// Core puzzle specification matching `puzzles.csv`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Puzzle {
    /// Puzzle identifier (`scored_0001..scored_1000` or `practice_0001..practice_0200`).
    pub id: String,
    /// Initial register contents mapped onto registers `0..starting_values.len()`.
    pub starting_values: Vec<u64>,
    /// Target integers that must each appear in at least one register.
    pub targets: Vec<u64>,
    /// Maximum legal integer allowed in any intermediate or final register.
    pub value_limit: u64,
    /// Register count (always 48 in competition inputs).
    pub registers: u8,
}

impl Puzzle {
    /// Validates structural puzzle preconditions against competition rules.
    pub fn validate_spec(&self) -> Result<(), VerifyError> {
        if usize::from(self.registers) != MAX_REGS {
            return Err(VerifyError::InvalidPuzzleSpec(format!(
                "expected {MAX_REGS} registers, got {}",
                self.registers
            )));
        }
        if self.value_limit == 0 || self.value_limit > MAX_VALUE_LIMIT {
            return Err(VerifyError::InvalidPuzzleSpec(format!(
                "value_limit {} out of 1..={MAX_VALUE_LIMIT}",
                self.value_limit
            )));
        }
        if self.starting_values.is_empty() || self.starting_values.len() > MAX_REGS {
            return Err(VerifyError::InvalidPuzzleSpec(format!(
                "starting_values length {} out of 1..={MAX_REGS}",
                self.starting_values.len()
            )));
        }
        for &s in &self.starting_values {
            if s == 0 || s > self.value_limit {
                return Err(VerifyError::InvalidPuzzleSpec(format!(
                    "starting value {s} out of 1..={}",
                    self.value_limit
                )));
            }
        }
        for &t in &self.targets {
            if t == 0 || t > self.value_limit {
                return Err(VerifyError::InvalidPuzzleSpec(format!(
                    "target {t} out of 1..={}",
                    self.value_limit
                )));
            }
        }
        Ok(())
    }

    /// Returns the largest target value (or 0 if `targets` is empty).
    #[inline]
    #[must_use]
    pub fn max_target(&self) -> u64 {
        self.targets.iter().copied().max().unwrap_or(0)
    }

    /// Returns `value_limit / max(targets)` headroom ratio (`>= 1.0` on valid puzzles).
    #[inline]
    #[must_use]
    pub fn headroom_ratio(&self) -> f64 {
        let m = self.max_target();
        if m == 0 {
            f64::INFINITY
        } else {
            self.value_limit as f64 / m as f64
        }
    }

    /// Flags tight `value_limit` puzzles (`value_limit <= 1.025 * max(targets)`).
    ///
    /// Roughly 10% of practice and scored puzzles fall in this regime (down to exact 1.0),
    /// where divisive overshoots and ceiling affine steps are frequently illegal.
    #[inline]
    #[must_use]
    pub fn is_tight(&self) -> bool {
        let m = self.max_target();
        if m == 0 {
            return false;
        }
        u128::from(self.value_limit.saturating_sub(m)) * 40 <= u128::from(m)
    }

    /// Remaining additive headroom `value_limit - val` before overshoot.
    #[inline]
    #[must_use]
    pub const fn slack(&self, val: u64) -> u64 {
        self.value_limit.saturating_sub(val)
    }

    /// Largest legal multiplier `m` such that `val * m <= value_limit`.
    #[inline]
    #[must_use]
    pub const fn max_multiplier(&self, val: u64) -> u64 {
        match self.value_limit.checked_div(val) {
            Some(m) => m,
            None => 0,
        }
    }

    /// Overflow-free check that `a * b <= value_limit`.
    #[inline]
    #[must_use]
    pub const fn can_multiply(&self, a: u64, b: u64) -> bool {
        a >= 1 && b >= 1 && (a as u128) * (b as u128) <= self.value_limit as u128
    }

    /// Returns unique targets not already present in `starting_values`.
    #[must_use]
    pub fn required_targets(&self) -> Vec<u64> {
        let mut req = Vec::with_capacity(self.targets.len());
        for &t in &self.targets {
            if !self.starting_values.contains(&t) && !req.contains(&t) {
                req.push(t);
            }
        }
        req.sort_unstable();
        req
    }

    /// Computes the trivial count lower bound `|set(targets) - set(starting_values)|`.
    #[must_use]
    pub fn trivial_lower_bound(&self) -> usize {
        self.required_targets().len()
    }
}

/// Generator family label from `practice_puzzles.csv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Family {
    Independent,
    Shared,
    Multiplicative,
    Mixed,
    Tiny,
}

impl Family {
    /// Returns the canonical lowercase string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Shared => "shared",
            Self::Multiplicative => "multiplicative",
            Self::Mixed => "mixed",
            Self::Tiny => "tiny",
        }
    }
}

/// Generator difficulty tier label from `practice_puzzles.csv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DesignTier {
    Easy,
    Medium,
    Hard,
}

impl DesignTier {
    /// Returns the canonical lowercase string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Easy => "easy",
            Self::Medium => "medium",
            Self::Hard => "hard",
        }
    }
}

/// Labeled practice puzzle row from `practice_puzzles.csv`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PracticePuzzle {
    /// Underlying puzzle specification.
    pub puzzle: Puzzle,
    /// Generator family label.
    pub family: Family,
    /// Generator difficulty tier.
    pub design_tier: DesignTier,
    /// Provided trivial count lower bound (`len(set(targets) - set(starting_values))`).
    pub lower_bound: usize,
}

/// Unified candidate solution payload exchanged across workspace layers.
#[derive(Clone, Debug)]
pub struct CandidateDag {
    /// Canonicalized (and potentially multi-instance rematerialized) Value-DAG.
    pub dag: crate::dag::ValueDag,
    /// Verified 48-register linear program.
    pub program: LinearProgram,
    /// Exact peak live registers required by `program`.
    pub peak_regs: u8,
    /// Operator or constructor provenance identifier.
    pub provenance: String,
    /// Wall-clock discovery cost in seconds.
    pub discovery_cost_sec: f64,
}

/// Comprehensive verification and parsing errors for programs, DAGs, and CSV inputs.
#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("invalid puzzle specification: {0}")]
    InvalidPuzzleSpec(String),
    #[error("invalid operator token: {0}")]
    InvalidOperator(String),
    #[error("register index {0} out of range 0..48")]
    RegisterOutOfRange(i64),
    #[error("invalid program JSON: {0}")]
    InvalidProgramJson(String),
    #[error("program length {len} exceeds limit {limit}")]
    TooManyInstructions { len: usize, limit: usize },
    #[error("serialized program size {bytes} exceeds limit {limit}")]
    CellBytesExceeded { bytes: usize, limit: usize },
    #[error("step {step}: source register {reg} is undefined")]
    UndefinedRegister { step: usize, reg: u8 },
    #[error("step {step}: illegal operation {op:?} on operands ({a}, {b}) under limit {limit}")]
    IllegalArithmetic {
        step: usize,
        op: Op,
        a: u64,
        b: u64,
        limit: u64,
    },
    #[error("missing target values: {0:?}")]
    UncoveredTargets(Vec<u64>),
    #[error("DAG node {node}: root register {reg} does not match starting_values")]
    InvalidDagRoot { node: u32, reg: u8 },
    #[error("DAG node {node}: operand {operand} is not strictly earlier in topological order")]
    NonTopologicalDag { node: u32, operand: u32 },
    #[error("DAG node {node}: recorded value {expected} differs from computed {actual:?}")]
    DagValueMismatch {
        node: u32,
        expected: u64,
        actual: Option<u64>,
    },
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("CSV error: {0}")]
    Csv(#[from] csv::Error),
}
