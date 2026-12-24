//! Generic integer optimization IR, global/enforced CP-SAT constraints, and solver backends.

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use hashbrown::{HashMap, HashSet};
use serde::{Deserialize, Serialize};

use crate::error::CpsatError;

const MAX_STDERR_CAPTURE_BYTES: usize = 65_536;

/// Decision variable domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum VarSpec {
    /// Boolean `{0, 1}`.
    Binary,
    /// Bounded integer `[lb, ub]`.
    Int { lb: i64, ub: i64 },
}

impl VarSpec {
    #[must_use]
    pub const fn bounds(self) -> (i64, i64) {
        match self {
            Self::Binary => (0, 1),
            Self::Int { lb, ub } => (lb, ub),
        }
    }
}

/// Boolean literal referencing a `Binary` variable index, optionally negated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoolLit {
    pub var: usize,
    #[serde(default)]
    pub negated: bool,
}

impl BoolLit {
    /// Positive literal `var`.
    #[must_use]
    pub const fn pos(var: usize) -> Self {
        Self {
            var,
            negated: false,
        }
    }

    /// Negated literal `!var`.
    #[must_use]
    pub const fn neg(var: usize) -> Self {
        Self { var, negated: true }
    }
}

/// Affine linear expression `offset + sum_k coeff_k * var_k`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearExprSpec {
    #[serde(default)]
    pub terms: Vec<(usize, i64)>,
    #[serde(default)]
    pub offset: i64,
}

impl LinearExprSpec {
    /// Constant integer expression.
    #[must_use]
    pub const fn constant(offset: i64) -> Self {
        Self {
            terms: Vec::new(),
            offset,
        }
    }

    /// Single-variable expression `var`.
    #[must_use]
    pub fn var(var: usize) -> Self {
        Self {
            terms: vec![(var, 1)],
            offset: 0,
        }
    }

    /// Single-variable affine expression `var + offset`.
    #[must_use]
    pub fn var_plus(var: usize, offset: i64) -> Self {
        Self {
            terms: vec![(var, 1)],
            offset,
        }
    }

    /// General coalesced affine expression.
    #[must_use]
    pub fn from_terms(terms: impl IntoIterator<Item = (usize, i64)>, offset: i64) -> Self {
        Self {
            terms: coalesce_terms(terms),
            offset,
        }
    }

    fn eval_i128(&self, values: &[i64]) -> Option<i128> {
        let mut acc = i128::from(self.offset);
        for &(v, c) in &self.terms {
            let val = *values.get(v)?;
            acc = acc.checked_add(i128::from(c).checked_mul(i128::from(val))?)?;
        }
        Some(acc)
    }
}

/// Linear constraint `lb <= sum_k coeff_k * var_k <= ub`, optionally reified by `only_enforce_if`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintSpec {
    /// Coalesced `(var_idx, coeff)` pairs with non-zero coefficients.
    pub terms: Vec<(usize, i64)>,
    /// Inclusive lower bound (`i64::MIN` for open lower side).
    pub lb: i64,
    /// Inclusive upper bound (`i64::MAX` for open upper side).
    pub ub: i64,
    /// Enforcement literals; constraint applies only when every literal is true.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub only_enforce_if: Vec<BoolLit>,
}

/// Half-open scheduling interval `[start, end)` with `end - start == size >= 0`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntervalSpec {
    pub start: LinearExprSpec,
    pub size: LinearExprSpec,
    pub end: LinearExprSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence: Option<BoolLit>,
}

/// Global CP-SAT constraints serialized uniformly across native OR-Tools and Python worker bridges.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlobalConstraintSpec {
    BoolOr {
        literals: Vec<BoolLit>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        only_enforce_if: Vec<BoolLit>,
    },
    AllDifferent {
        vars: Vec<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        only_enforce_if: Vec<BoolLit>,
    },
    MaxEquality {
        target: usize,
        vars: Vec<usize>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        only_enforce_if: Vec<BoolLit>,
    },
    Cumulative {
        intervals: Vec<usize>,
        demands: Vec<LinearExprSpec>,
        capacity: LinearExprSpec,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        only_enforce_if: Vec<BoolLit>,
    },
}

fn coalesce_terms(terms: impl IntoIterator<Item = (usize, i64)>) -> Vec<(usize, i64)> {
    let mut merged: Vec<(usize, i64)> = terms.into_iter().filter(|&(_, c)| c != 0).collect();
    merged.sort_unstable_by_key(|&(v, _)| v);
    let mut coalesced: Vec<(usize, i64)> = Vec::with_capacity(merged.len());
    for (v, c) in merged {
        if let Some(last) = coalesced.last_mut()
            && last.0 == v
        {
            last.1 = last
                .1
                .checked_add(c)
                .expect("exact model constraint coefficient overflow");
        } else {
            coalesced.push((v, c));
        }
    }
    coalesced.retain(|&(_, c)| c != 0);
    coalesced
}

fn eval_bool_lit(lit: BoolLit, values: &[i64]) -> Option<bool> {
    let val = *values.get(lit.var)?;
    if val != 0 && val != 1 {
        return None;
    }
    let raw = val == 1;
    Some(if lit.negated { !raw } else { raw })
}

fn enfs_all_true(enfs: &[BoolLit], values: &[i64]) -> Option<bool> {
    for &lit in enfs {
        if !eval_bool_lit(lit, values)? {
            return Some(false);
        }
    }
    Some(true)
}

/// Generic minimization MILP / CP-SAT model passed to [`ExactSolverBackend`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExactModel {
    /// Variables in allocation order.
    pub vars: Vec<VarSpec>,
    /// Linear constraints (optionally enforced by Boolean literals).
    pub constraints: Vec<ConstraintSpec>,
    /// Minimization linear objective terms `(var_idx, coeff)`.
    pub obj_coeffs: Vec<(usize, i64)>,
    /// Optional incumbent hint `(var_idx, value)` pairs.
    pub hints: Vec<(usize, i64)>,
    /// Scheduling interval definitions referenced by `GlobalConstraintSpec::Cumulative`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intervals: Vec<IntervalSpec>,
    /// Global CP-SAT constraints.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub globals: Vec<GlobalConstraintSpec>,
}

impl ExactModel {
    /// Creates an empty minimization model.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a binary `{0, 1}` variable and returns its index.
    pub fn add_binary(&mut self) -> usize {
        let idx = self.vars.len();
        self.vars.push(VarSpec::Binary);
        idx
    }

    /// Allocates a bounded integer variable `[lb, ub]` and returns its index.
    pub fn add_int(&mut self, lb: i64, ub: i64) -> usize {
        let idx = self.vars.len();
        self.vars.push(VarSpec::Int { lb, ub });
        idx
    }

    /// Returns `true` when the model uses CP-SAT global, interval, or enforced constraints.
    #[must_use]
    pub fn has_cp_constraints(&self) -> bool {
        !self.intervals.is_empty()
            || !self.globals.is_empty()
            || self
                .constraints
                .iter()
                .any(|c| !c.only_enforce_if.is_empty())
    }

    /// Adds `lb <= sum_i coeff_i * var_i <= ub`, coalescing duplicate variable terms.
    pub fn add_constraint(
        &mut self,
        terms: impl IntoIterator<Item = (usize, i64)>,
        lb: i64,
        ub: i64,
    ) {
        self.add_enforced_constraint(terms, lb, ub, Vec::new());
    }

    /// Adds a linear constraint enforced only when every literal in `only_enforce_if` is true.
    pub fn add_enforced_constraint(
        &mut self,
        terms: impl IntoIterator<Item = (usize, i64)>,
        lb: i64,
        ub: i64,
        only_enforce_if: Vec<BoolLit>,
    ) {
        if lb == i64::MIN && ub == i64::MAX {
            return;
        }
        let coalesced = coalesce_terms(terms);
        self.constraints.push(ConstraintSpec {
            terms: coalesced,
            lb,
            ub,
            only_enforce_if,
        });
    }

    /// Adds equality constraint `sum_i coeff_i * var_i == rhs`.
    pub fn add_eq(&mut self, terms: impl IntoIterator<Item = (usize, i64)>, rhs: i64) {
        self.add_constraint(terms, rhs, rhs);
    }

    /// Adds upper-bounded constraint `sum_i coeff_i * var_i <= ub`.
    pub fn add_le(&mut self, terms: impl IntoIterator<Item = (usize, i64)>, ub: i64) {
        self.add_constraint(terms, i64::MIN, ub);
    }

    /// Adds lower-bounded constraint `sum_i coeff_i * var_i >= lb`.
    pub fn add_ge(&mut self, terms: impl IntoIterator<Item = (usize, i64)>, lb: i64) {
        self.add_constraint(terms, lb, i64::MAX);
    }

    /// Adds a Boolean disjunction clause (`OR literals`), optionally enforced.
    pub fn add_bool_or(&mut self, literals: Vec<BoolLit>, only_enforce_if: Vec<BoolLit>) {
        self.globals.push(GlobalConstraintSpec::BoolOr {
            literals,
            only_enforce_if,
        });
    }

    /// Adds an `AllDifferent(vars)` global constraint.
    pub fn add_all_different(&mut self, vars: Vec<usize>) {
        self.globals.push(GlobalConstraintSpec::AllDifferent {
            vars,
            only_enforce_if: Vec::new(),
        });
    }

    /// Adds `target == max(vars)`.
    pub fn add_max_equality(&mut self, target: usize, vars: Vec<usize>) {
        self.globals.push(GlobalConstraintSpec::MaxEquality {
            target,
            vars,
            only_enforce_if: Vec::new(),
        });
    }

    /// Adds a mandatory scheduling interval `[start, end)` and returns its index.
    pub fn add_interval(
        &mut self,
        start: LinearExprSpec,
        size: LinearExprSpec,
        end: LinearExprSpec,
    ) -> usize {
        let idx = self.intervals.len();
        self.intervals.push(IntervalSpec {
            start,
            size,
            end,
            presence: None,
        });
        idx
    }

    /// Adds an optional scheduling interval active only when `presence` is true.
    pub fn add_optional_interval(
        &mut self,
        start: LinearExprSpec,
        size: LinearExprSpec,
        end: LinearExprSpec,
        presence: BoolLit,
    ) -> usize {
        let idx = self.intervals.len();
        self.intervals.push(IntervalSpec {
            start,
            size,
            end,
            presence: Some(presence),
        });
        idx
    }

    /// Adds a half-open cumulative capacity constraint across `intervals` with `demands <= capacity`.
    pub fn add_cumulative(
        &mut self,
        intervals: Vec<usize>,
        demands: Vec<LinearExprSpec>,
        capacity: LinearExprSpec,
    ) {
        assert_eq!(intervals.len(), demands.len());
        self.globals.push(GlobalConstraintSpec::Cumulative {
            intervals,
            demands,
            capacity,
            only_enforce_if: Vec::new(),
        });
    }

    /// Sets the minimization objective `sum_i coeff_i * var_i`, coalescing repeated variables.
    pub fn set_objective(&mut self, terms: impl IntoIterator<Item = (usize, i64)>) {
        let mut map: HashMap<usize, i64> = HashMap::new();
        for (v, c) in terms {
            if c != 0 {
                let entry = map.entry(v).or_insert(0);
                *entry = entry
                    .checked_add(c)
                    .expect("exact model objective coefficient overflow");
            }
        }
        let mut obj: Vec<(usize, i64)> = map.into_iter().filter(|&(_, c)| c != 0).collect();
        obj.sort_unstable_by_key(|&(v, _)| v);
        self.obj_coeffs = obj;
    }

    /// Records a warm-start hint `(var_idx, val)`.
    pub fn add_hint(&mut self, var: usize, val: i64) {
        self.hints.push((var, val));
    }

    /// Verifies in `i128` that `values` satisfies every bound, linear, enforced, interval,
    /// and global constraint row.
    #[must_use]
    pub fn verify_solution(&self, values: &[i64]) -> bool {
        if values.len() != self.vars.len() {
            return false;
        }
        for (&val, &spec) in values.iter().zip(&self.vars) {
            let (lb, ub) = spec.bounds();
            if val < lb || val > ub {
                return false;
            }
        }
        for c in &self.constraints {
            let Some(active) = enfs_all_true(&c.only_enforce_if, values) else {
                return false;
            };
            if !active {
                continue;
            }
            let mut sum: i128 = 0;
            for &(v, coeff) in &c.terms {
                let Some(&val) = values.get(v) else {
                    return false;
                };
                sum += i128::from(coeff) * i128::from(val);
            }
            if c.lb != i64::MIN && sum < i128::from(c.lb) {
                return false;
            }
            if c.ub != i64::MAX && sum > i128::from(c.ub) {
                return false;
            }
        }
        let mut iv_evals: Vec<Option<(i128, i128, i128)>> =
            Vec::with_capacity(self.intervals.len());
        for iv in &self.intervals {
            let present = match iv.presence {
                None => true,
                Some(lit) => {
                    let Some(p) = eval_bool_lit(lit, values) else {
                        return false;
                    };
                    p
                }
            };
            if !present {
                iv_evals.push(None);
                continue;
            }
            let (Some(st), Some(sz), Some(en)) = (
                iv.start.eval_i128(values),
                iv.size.eval_i128(values),
                iv.end.eval_i128(values),
            ) else {
                return false;
            };
            if sz < 0 || st.checked_add(sz) != Some(en) {
                return false;
            }
            iv_evals.push(Some((st, sz, en)));
        }
        for g in &self.globals {
            match g {
                GlobalConstraintSpec::BoolOr {
                    literals,
                    only_enforce_if,
                } => {
                    let Some(active) = enfs_all_true(only_enforce_if, values) else {
                        return false;
                    };
                    if active {
                        let mut any_true = false;
                        for &lit in literals {
                            let Some(b) = eval_bool_lit(lit, values) else {
                                return false;
                            };
                            any_true |= b;
                        }
                        if !any_true {
                            return false;
                        }
                    }
                }
                GlobalConstraintSpec::AllDifferent {
                    vars,
                    only_enforce_if,
                } => {
                    let Some(active) = enfs_all_true(only_enforce_if, values) else {
                        return false;
                    };
                    if active {
                        let mut seen = HashSet::with_capacity(vars.len());
                        for &v in vars {
                            let Some(&val) = values.get(v) else {
                                return false;
                            };
                            if !seen.insert(val) {
                                return false;
                            }
                        }
                    }
                }
                GlobalConstraintSpec::MaxEquality {
                    target,
                    vars,
                    only_enforce_if,
                } => {
                    let Some(active) = enfs_all_true(only_enforce_if, values) else {
                        return false;
                    };
                    if active {
                        let Some(&tv) = values.get(*target) else {
                            return false;
                        };
                        let mut mx = i64::MIN;
                        if vars.is_empty() {
                            return false;
                        }
                        for &v in vars {
                            let Some(&val) = values.get(v) else {
                                return false;
                            };
                            mx = mx.max(val);
                        }
                        if tv != mx {
                            return false;
                        }
                    }
                }
                GlobalConstraintSpec::Cumulative {
                    intervals,
                    demands,
                    capacity,
                    only_enforce_if,
                } => {
                    let Some(active) = enfs_all_true(only_enforce_if, values) else {
                        return false;
                    };
                    if active {
                        if intervals.len() != demands.len() {
                            return false;
                        }
                        let Some(cap) = capacity.eval_i128(values) else {
                            return false;
                        };
                        if cap < 0 {
                            return false;
                        }
                        let mut events: Vec<(i128, i128)> = Vec::with_capacity(intervals.len() * 2);
                        for (&iv_idx, dem_expr) in intervals.iter().zip(demands.iter()) {
                            let Some(opt_span) = iv_evals.get(iv_idx) else {
                                return false;
                            };
                            let Some((st, sz, en)) = *opt_span else {
                                continue;
                            };
                            let Some(dem) = dem_expr.eval_i128(values) else {
                                return false;
                            };
                            if dem < 0 {
                                return false;
                            }
                            if sz > 0 && dem > 0 {
                                events.push((st, dem));
                                events.push((en, -dem));
                            }
                        }
                        // Sort negative deltas before positive deltas at equal timestamps `[start, end)`.
                        events.sort_unstable_by_key(|&(t, d)| (t, d));
                        let mut load: i128 = 0;
                        for (_, delta) in events {
                            load += delta;
                            if load > cap {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

/// Time, thread, seed, and early-stop settings passed to [`ExactSolverBackend`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SolveConfig {
    /// Wall-clock solver timeout in seconds.
    pub time_limit_secs: f64,
    /// Number of parallel search workers (`>= 1`).
    pub num_workers: usize,
    /// Deterministic PRNG seed.
    pub seed: u32,
    /// Return immediately after finding the first feasible assignment.
    #[serde(default)]
    pub stop_after_first_solution: bool,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            time_limit_secs: 5.0,
            num_workers: 4,
            seed: 42,
            stop_after_first_solution: false,
        }
    }
}

/// Solve outcome status.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolveStatus {
    Optimal,
    Feasible,
    Infeasible,
    Unknown,
    ModelInvalid,
}

impl SolveStatus {
    /// Returns `true` for `Optimal` or `Feasible`.
    #[must_use]
    pub const fn is_feasible(self) -> bool {
        matches!(self, Self::Optimal | Self::Feasible)
    }
}

/// Verified assignment returned by [`ExactSolverBackend`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolveOutput {
    pub status: SolveStatus,
    pub values: Vec<i64>,
    pub best_bound: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic: Option<String>,
}

/// Selects the underlying solver engine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum BackendChoice {
    /// Pure-Rust default MILP branch-and-bound solver (`microlp`).
    #[default]
    Microlp,
    /// Pure-Rust lazy clause generation CP-SAT solver (`pumpkin-solver`).
    Pumpkin,
    /// External command subprocess speaking JSON / persistent NDJSON over stdio.
    Subprocess(Vec<String>),
    /// Native Google OR-Tools C++ CP-SAT engine (requires `--features ortools`).
    OrTools,
}

/// Interchangeable interface isolating MILP/CP-SAT backends from hypergraph models.
pub trait ExactSolverBackend {
    /// Solves `model` to minimization within `cfg`.
    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError>;
}

/// Dispatches `model` to the configured [`BackendChoice`].
pub fn solve_with_choice(
    choice: &BackendChoice,
    model: &ExactModel,
    cfg: &SolveConfig,
) -> Result<SolveOutput, CpsatError> {
    match choice {
        BackendChoice::Microlp => MicrolpBackend.solve(model, cfg),
        BackendChoice::Pumpkin => PumpkinBackend.solve(model, cfg),
        BackendChoice::Subprocess(cmd) => SubprocessBackend::new(cmd.clone()).solve(model, cfg),
        BackendChoice::OrTools => solve_ortools(model, cfg),
    }
}

#[cfg(feature = "ortools")]
fn solve_ortools(model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
    OrToolsBackend.solve(model, cfg)
}

#[cfg(not(feature = "ortools"))]
fn solve_ortools(_model: &ExactModel, _cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
    Err(CpsatError::BackendUnavailable(
        "OR-Tools native backend requires building with `--features ortools`".to_owned(),
    ))
}

/// Pure-Rust MILP branch-and-bound backend powered by `microlp`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MicrolpBackend;

impl ExactSolverBackend for MicrolpBackend {
    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
        use microlp::{
            ComparisonOp, Error as LpError, OptimizationDirection, Problem, SolveOptions,
        };

        if model.has_cp_constraints() {
            return Err(CpsatError::BackendUnavailable(
                "microlp backend does not support CP-SAT enforced, interval, or global constraints"
                    .to_owned(),
            ));
        }

        let mut obj_by_var = vec![0.0f64; model.vars.len()];
        for &(v, c) in &model.obj_coeffs {
            obj_by_var[v] = c as f64;
        }

        let mut problem = Problem::new(OptimizationDirection::Minimize);
        let mut lp_vars = Vec::with_capacity(model.vars.len());
        for (idx, &spec) in model.vars.iter().enumerate() {
            let cost = obj_by_var[idx];
            let v = match spec {
                VarSpec::Binary => problem.add_binary_var(cost),
                VarSpec::Int { lb, ub } => problem.add_integer_var(cost, (lb as f64, ub as f64)),
            };
            lp_vars.push(v);
        }

        for c in &model.constraints {
            if c.terms.is_empty() {
                let mut ok = true;
                if c.lb != i64::MIN && 0 < c.lb {
                    ok = false;
                }
                if c.ub != i64::MAX && 0 > c.ub {
                    ok = false;
                }
                if !ok {
                    return Ok(SolveOutput {
                        status: SolveStatus::Infeasible,
                        values: Vec::new(),
                        best_bound: None,
                        diagnostic: None,
                    });
                }
                continue;
            }
            let row_terms: Vec<_> = c
                .terms
                .iter()
                .map(|&(v, coef)| (lp_vars[v], coef as f64))
                .collect();
            if c.lb == c.ub {
                problem.add_constraint(&row_terms, ComparisonOp::Eq, c.lb as f64);
            } else {
                if c.lb != i64::MIN {
                    problem.add_constraint(&row_terms, ComparisonOp::Ge, c.lb as f64);
                }
                if c.ub != i64::MAX {
                    problem.add_constraint(&row_terms, ComparisonOp::Le, c.ub as f64);
                }
            }
        }

        let warm_start = if model.hints.is_empty() {
            None
        } else {
            let mut hint_map = HashMap::with_capacity(model.hints.len());
            for &(v, val) in &model.hints {
                if v < lp_vars.len() {
                    hint_map.insert(v, val);
                }
            }
            if hint_map.is_empty() {
                None
            } else {
                let mut entries: Vec<(usize, i64)> = hint_map.into_iter().collect();
                entries.sort_unstable_by_key(|&(v, _)| v);
                Some(
                    entries
                        .into_iter()
                        .map(|(v, val)| (lp_vars[v], val as f64))
                        .collect(),
                )
            }
        };

        let mut opts = SolveOptions::default();
        opts.time_limit = Some(Duration::from_secs_f64(cfg.time_limit_secs.max(0.01)));
        opts.warm_start = warm_start;

        match problem.solve_with(opts) {
            Ok(outcome) => match outcome.into_solution() {
                Ok(sol) => {
                    let values: Vec<i64> = lp_vars
                        .iter()
                        .map(|&lv| sol.var_value(lv).round() as i64)
                        .collect();
                    if !model.verify_solution(&values) {
                        return Ok(SolveOutput {
                            status: SolveStatus::Unknown,
                            values: Vec::new(),
                            best_bound: None,
                            diagnostic: None,
                        });
                    }
                    let status = match sol.status() {
                        microlp::SolutionStatus::Optimal => SolveStatus::Optimal,
                        microlp::SolutionStatus::Feasible => SolveStatus::Feasible,
                    };
                    Ok(SolveOutput {
                        status,
                        values,
                        best_bound: if status == SolveStatus::Optimal {
                            Some(sol.objective())
                        } else {
                            None
                        },
                        diagnostic: None,
                    })
                }
                Err(_) => Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: None,
                }),
            },
            Err(LpError::Infeasible) => Ok(SolveOutput {
                status: SolveStatus::Infeasible,
                values: Vec::new(),
                best_bound: None,
                diagnostic: None,
            }),
            Err(LpError::Unbounded) => Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
                diagnostic: None,
            }),
            Err(e) => Err(CpsatError::BackendFailed(format!("microlp failed: {e}"))),
        }
    }
}

/// Pure-Rust lazy clause generation CP-SAT backend powered by `pumpkin-solver`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PumpkinBackend;

impl ExactSolverBackend for PumpkinBackend {
    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
        use std::ops::ControlFlow;

        use pumpkin_solver::Solver;
        use pumpkin_solver::conflict_resolvers::resolvers::ResolutionResolver;
        use pumpkin_solver::core::DefaultBrancher;
        use pumpkin_solver::core::optimisation::OptimisationDirection;
        use pumpkin_solver::core::optimisation::linear_sat_unsat::LinearSatUnsat;
        use pumpkin_solver::core::results::{
            OptimisationResult, ProblemSolution, SatisfactionResult, SolutionReference,
        };
        use pumpkin_solver::core::termination::TimeBudget;
        use pumpkin_solver::core::variables::TransformableVariable;
        use pumpkin_solver::{equals, greater_than_or_equals, less_than_or_equals};

        if model.has_cp_constraints() {
            return Err(CpsatError::BackendUnavailable(
                "pumpkin backend does not support CP-SAT enforced, interval, or global constraints"
                    .to_owned(),
            ));
        }

        // Guard against huge MILP relaxations better handled by Microlp or OR-Tools.
        if model.vars.len() > 4_000 {
            return Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
                diagnostic: None,
            });
        }

        let mut solver = Solver::default();
        let mut pvars = Vec::with_capacity(model.vars.len());
        for &spec in &model.vars {
            let (lb, ub) = spec.bounds();
            let (Ok(l32), Ok(u32)) = (i32::try_from(lb), i32::try_from(ub)) else {
                return Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: None,
                });
            };
            pvars.push(solver.new_bounded_integer(l32, u32));
        }

        let tag = solver.new_constraint_tag();
        for c in &model.constraints {
            let mut terms = Vec::with_capacity(c.terms.len());
            for &(v, coef) in &c.terms {
                let Ok(c32) = i32::try_from(coef) else {
                    return Ok(SolveOutput {
                        status: SolveStatus::Unknown,
                        values: Vec::new(),
                        best_bound: None,
                        diagnostic: None,
                    });
                };
                terms.push(pvars[v].scaled(c32));
            }
            if c.lb == c.ub {
                let Ok(rhs) = i32::try_from(c.lb) else {
                    return Ok(SolveOutput {
                        status: SolveStatus::Unknown,
                        values: Vec::new(),
                        best_bound: None,
                        diagnostic: None,
                    });
                };
                solver.add_constraint(equals(terms, rhs, tag)).post();
            } else {
                if c.ub != i64::MAX {
                    let Ok(ub32) = i32::try_from(c.ub) else {
                        return Ok(SolveOutput {
                            status: SolveStatus::Unknown,
                            values: Vec::new(),
                            best_bound: None,
                            diagnostic: None,
                        });
                    };
                    solver
                        .add_constraint(less_than_or_equals(terms.clone(), ub32, tag))
                        .post();
                }
                if c.lb != i64::MIN {
                    let Ok(lb32) = i32::try_from(c.lb) else {
                        return Ok(SolveOutput {
                            status: SolveStatus::Unknown,
                            values: Vec::new(),
                            best_bound: None,
                            diagnostic: None,
                        });
                    };
                    solver
                        .add_constraint(greater_than_or_equals(terms, lb32, tag))
                        .post();
                }
            }
        }

        let mut budget =
            TimeBudget::starting_now(Duration::from_secs_f64(cfg.time_limit_secs.max(0.01)));
        let mut brancher = solver.default_brancher();
        let mut resolver = ResolutionResolver::default();

        if model.obj_coeffs.is_empty() {
            return match solver.satisfy(&mut brancher, &mut budget, &mut resolver) {
                SatisfactionResult::Satisfiable(sat) => {
                    let sol = sat.solution();
                    let values: Vec<i64> = pvars
                        .iter()
                        .map(|&pv| i64::from(sol.get_integer_value(pv)))
                        .collect();
                    let valid = model.verify_solution(&values);
                    Ok(SolveOutput {
                        status: if valid {
                            SolveStatus::Optimal
                        } else {
                            SolveStatus::Unknown
                        },
                        values: if valid { values } else { Vec::new() },
                        best_bound: Some(0.0),
                        diagnostic: None,
                    })
                }
                SatisfactionResult::Unsatisfiable(_, _, _) => Ok(SolveOutput {
                    status: SolveStatus::Infeasible,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: None,
                }),
                SatisfactionResult::Unknown(_, _, _) => Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: None,
                }),
            };
        }

        let mut min_sum: i128 = 0;
        let mut max_sum: i128 = 0;
        let mut obj_terms = Vec::with_capacity(model.obj_coeffs.len() + 1);
        for &(v, c) in &model.obj_coeffs {
            let Ok(c32) = i32::try_from(c) else {
                return Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: None,
                });
            };
            let (vlb, vub) = model.vars[v].bounds();
            let a = i128::from(c) * i128::from(vlb);
            let b = i128::from(c) * i128::from(vub);
            min_sum += a.min(b);
            max_sum += a.max(b);
            obj_terms.push(pvars[v].scaled(c32));
        }

        let (Ok(olb), Ok(oub)) = (i32::try_from(min_sum), i32::try_from(max_sum)) else {
            return Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
                diagnostic: None,
            });
        };

        let obj_var = solver.new_bounded_integer(olb, oub);
        obj_terms.push(obj_var.scaled(-1));
        solver.add_constraint(equals(obj_terms, 0, tag)).post();

        let callback =
            |_: &Solver, _: SolutionReference<'_>, _: &DefaultBrancher, _: &ResolutionResolver| {
                ControlFlow::<()>::Continue(())
            };
        let proc = LinearSatUnsat::new(OptimisationDirection::Minimise, obj_var, callback);

        match solver.optimise(&mut brancher, &mut budget, &mut resolver, proc) {
            OptimisationResult::Optimal(sol) => {
                let values: Vec<i64> = pvars
                    .iter()
                    .map(|&pv| i64::from(sol.get_integer_value(pv)))
                    .collect();
                let obj = f64::from(sol.get_integer_value(obj_var));
                if !model.verify_solution(&values) {
                    return Ok(SolveOutput {
                        status: SolveStatus::Unknown,
                        values: Vec::new(),
                        best_bound: None,
                        diagnostic: None,
                    });
                }
                Ok(SolveOutput {
                    status: SolveStatus::Optimal,
                    values,
                    best_bound: Some(obj),
                    diagnostic: None,
                })
            }
            OptimisationResult::Satisfiable(sol) | OptimisationResult::Stopped(sol, ()) => {
                let values: Vec<i64> = pvars
                    .iter()
                    .map(|&pv| i64::from(sol.get_integer_value(pv)))
                    .collect();
                if !model.verify_solution(&values) {
                    return Ok(SolveOutput {
                        status: SolveStatus::Unknown,
                        values: Vec::new(),
                        best_bound: None,
                        diagnostic: None,
                    });
                }
                Ok(SolveOutput {
                    status: SolveStatus::Feasible,
                    values,
                    best_bound: None,
                    diagnostic: None,
                })
            }
            OptimisationResult::Unsatisfiable => Ok(SolveOutput {
                status: SolveStatus::Infeasible,
                values: Vec::new(),
                best_bound: None,
                diagnostic: None,
            }),
            OptimisationResult::Unknown => Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
                diagnostic: None,
            }),
        }
    }
}

#[derive(Serialize)]
struct SubprocessPayload<'a> {
    model: &'a ExactModel,
    config: &'a SolveConfig,
}

fn spawn_stderr_drain(stderr: std::process::ChildStderr) -> (Arc<Mutex<String>>, JoinHandle<()>) {
    let buf = Arc::new(Mutex::new(String::new()));
    let buf_clone = Arc::clone(&buf);
    let handle = thread::spawn(move || {
        let mut reader = stderr;
        let mut chunk = [0u8; 4_096];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if let Ok(mut s) = buf_clone.lock()
                        && s.len() < MAX_STDERR_CAPTURE_BYTES
                    {
                        let avail = MAX_STDERR_CAPTURE_BYTES - s.len();
                        let take = n.min(avail);
                        s.push_str(&String::from_utf8_lossy(&chunk[..take]));
                    }
                }
            }
        }
    });
    (buf, handle)
}

struct PersistentWorker {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Result<String, std::io::Error>>,
    stdout_thread: Option<JoinHandle<()>>,
    stderr_buf: Arc<Mutex<String>>,
    stderr_thread: Option<JoinHandle<()>>,
}

impl PersistentWorker {
    fn spawn(cmd: &[String]) -> Result<Self, CpsatError> {
        let Some((prog, args)) = cmd.split_first() else {
            return Err(CpsatError::BackendUnavailable(
                "subprocess command vector is empty".to_owned(),
            ));
        };
        let mut child = Command::new(prog)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().ok_or_else(|| {
            CpsatError::BackendFailed("subprocess missing stdout pipe".to_owned())
        })?;
        let stderr = child.stderr.take().ok_or_else(|| {
            CpsatError::BackendFailed("subprocess missing stderr pipe".to_owned())
        })?;

        let (stderr_buf, stderr_thread) = spawn_stderr_drain(stderr);
        let (tx, rx) = mpsc::sync_channel::<Result<String, std::io::Error>>(1);
        let stdout_thread = thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        if tx.send(Ok(line.clone())).is_err() {
                            break;
                        }
                    }
                    Err(err) => {
                        let _ = tx.send(Err(err));
                        break;
                    }
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            rx,
            stdout_thread: Some(stdout_thread),
            stderr_buf,
            stderr_thread: Some(stderr_thread),
        })
    }

    fn stderr_snapshot(&self) -> String {
        self.stderr_buf
            .lock()
            .map_or_else(|_| String::new(), |s| s.clone())
    }

    fn kill_and_reap(mut self) {
        let _ = self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.stdout_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
    }

    fn exchange(
        &mut self,
        payload: &[u8],
        timeout: Duration,
    ) -> Result<Option<String>, std::io::Error> {
        let Some(ref mut stdin) = self.stdin else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "worker stdin closed",
            ));
        };
        stdin.write_all(payload)?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;

        match self.rx.recv_timeout(timeout) {
            Ok(Ok(line)) => Ok(Some(line)),
            Ok(Err(err)) => Err(err),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "worker stdout closed before response",
            )),
        }
    }
}

impl Drop for PersistentWorker {
    fn drop(&mut self) {
        let _ = self.stdin.take();
        let deadline = Instant::now() + Duration::from_millis(50);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) | Err(_) => break,
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(5));
                }
                Ok(None) => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        if let Some(h) = self.stdout_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
    }
}

/// External subprocess solver speaking one-shot JSON or persistent NDJSON (`--worker`) over stdio.
#[derive(Clone)]
pub struct SubprocessBackend {
    cmd: Vec<String>,
    persistent: bool,
    worker: Arc<Mutex<Option<PersistentWorker>>>,
}

impl std::fmt::Debug for SubprocessBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SubprocessBackend")
            .field("cmd", &self.cmd)
            .field("persistent", &self.persistent)
            .finish_non_exhaustive()
    }
}

impl SubprocessBackend {
    /// Creates a backend auto-enabling persistent NDJSON `--worker` mode for `solve_exact.py`
    /// or commands already containing `--worker`.
    #[must_use]
    pub fn new(mut cmd: Vec<String>) -> Self {
        let has_worker_flag = cmd.iter().any(|tok| tok == "--worker");
        let is_solve_exact = cmd.iter().any(|tok| tok.ends_with("solve_exact.py"));
        let persistent = has_worker_flag || is_solve_exact;
        if is_solve_exact && !has_worker_flag {
            cmd.push("--worker".to_owned());
        }
        Self {
            cmd,
            persistent,
            worker: Arc::new(Mutex::new(None)),
        }
    }

    /// Creates a strictly one-shot subprocess backend without `--worker` reuse.
    #[must_use]
    pub fn new_one_shot(cmd: Vec<String>) -> Self {
        Self {
            cmd,
            persistent: false,
            worker: Arc::new(Mutex::new(None)),
        }
    }

    fn solve_one_shot(
        &self,
        model: &ExactModel,
        cfg: &SolveConfig,
    ) -> Result<SolveOutput, CpsatError> {
        let Some((prog, args)) = self.cmd.split_first() else {
            return Err(CpsatError::BackendUnavailable(
                "subprocess command vector is empty".to_owned(),
            ));
        };
        let mut child = Command::new(prog)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;

        let stderr = child.stderr.take().ok_or_else(|| {
            CpsatError::BackendFailed("subprocess missing stderr pipe".to_owned())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            CpsatError::BackendFailed("subprocess missing stdout pipe".to_owned())
        })?;
        let (stderr_buf, stderr_thread) = spawn_stderr_drain(stderr);
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<u8>, std::io::Error>>(1);
        let stdout_thread = thread::spawn(move || {
            let mut r = stdout;
            let mut buf = Vec::new();
            let res = r.read_to_end(&mut buf).map(|_| buf);
            let _ = tx.send(res);
        });

        let payload = serde_json::to_vec(&SubprocessPayload { model, config: cfg })?;
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&payload);
        }

        let timeout = Duration::from_secs_f64(cfg.time_limit_secs.max(0.01) + 5.0);
        let recv_res = rx.recv_timeout(timeout);
        let stdout_buf = match recv_res {
            Ok(Ok(buf)) => buf,
            Ok(Err(err)) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_thread.join();
                let _ = stderr_thread.join();
                return Err(CpsatError::Io(err));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_thread.join();
                let _ = stderr_thread.join();
                return Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: Some("one-shot subprocess timeout".to_owned()),
                });
            }
        };
        let status = child.wait()?;
        let _ = stdout_thread.join();
        let _ = stderr_thread.join();
        if !status.success() {
            let err_buf = stderr_buf
                .lock()
                .map_or_else(|_| String::new(), |s| s.clone());
            return Err(CpsatError::BackendFailed(format!(
                "subprocess exited with {status}: {err_buf}"
            )));
        }
        let out: SolveOutput = serde_json::from_slice(&stdout_buf)?;
        if out.status.is_feasible() && !model.verify_solution(&out.values) {
            return Err(CpsatError::BackendFailed(
                "subprocess returned solution failing feasibility check".to_owned(),
            ));
        }
        Ok(out)
    }

    fn solve_persistent(
        &self,
        model: &ExactModel,
        cfg: &SolveConfig,
    ) -> Result<SolveOutput, CpsatError> {
        let payload = serde_json::to_vec(&SubprocessPayload { model, config: cfg })?;
        let timeout = Duration::from_secs_f64(cfg.time_limit_secs.max(0.01) + 5.0);
        let mut guard = self.worker.lock().map_err(|_| {
            CpsatError::BackendFailed("subprocess worker mutex poisoned".to_owned())
        })?;

        let mut last_err: Option<String> = None;
        for attempt in 0..2 {
            if guard.is_none() {
                *guard = Some(PersistentWorker::spawn(&self.cmd)?);
            }
            let exchange_res = guard
                .as_mut()
                .expect("worker spawned")
                .exchange(&payload, timeout);
            match exchange_res {
                Ok(Some(line)) => {
                    let out: SolveOutput = serde_json::from_str(&line).map_err(|err| {
                        CpsatError::BackendFailed(format!("invalid worker NDJSON line: {err}"))
                    })?;
                    if out.status.is_feasible() && !model.verify_solution(&out.values) {
                        return Err(CpsatError::BackendFailed(
                            "subprocess worker returned solution failing feasibility check"
                                .to_owned(),
                        ));
                    }
                    return Ok(out);
                }
                Ok(None) => {
                    if let Some(w) = guard.take() {
                        w.kill_and_reap();
                    }
                    return Ok(SolveOutput {
                        status: SolveStatus::Unknown,
                        values: Vec::new(),
                        best_bound: None,
                        diagnostic: Some("persistent subprocess worker timeout".to_owned()),
                    });
                }
                Err(err) => {
                    let stderr_tail = guard
                        .as_ref()
                        .map_or_else(String::new, PersistentWorker::stderr_snapshot);
                    if let Some(w) = guard.take() {
                        w.kill_and_reap();
                    }
                    last_err = Some(format!("{err}: {stderr_tail}"));
                    if attempt == 1 {
                        break;
                    }
                }
            }
        }
        Err(CpsatError::BackendFailed(format!(
            "persistent subprocess worker failed after restart: {}",
            last_err.unwrap_or_default()
        )))
    }
}

impl ExactSolverBackend for SubprocessBackend {
    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
        if self.persistent {
            self.solve_persistent(model, cfg)
        } else {
            self.solve_one_shot(model, cfg)
        }
    }
}

/// Native Google OR-Tools C++ CP-SAT backend compiled behind `--features ortools`.
#[cfg(feature = "ortools")]
#[derive(Clone, Copy, Debug, Default)]
pub struct OrToolsBackend;

#[cfg(feature = "ortools")]
fn to_cpsat_linear(
    spec: &LinearExprSpec,
    cp_vars: &[cpsat_rs::vars::IntVar],
) -> cpsat_rs::expressions::LinearExpr {
    let mut expr = cpsat_rs::expressions::LinearExpr::constant(spec.offset);
    for &(v, c) in &spec.terms {
        expr.add_term(cp_vars[v], c);
    }
    expr
}

#[cfg(feature = "ortools")]
fn resolve_bool_lit(
    lit: BoolLit,
    bool_vars: &[Option<cpsat_rs::vars::BoolVar>],
) -> Result<cpsat_rs::vars::BoolVar, CpsatError> {
    let Some(Some(bv)) = bool_vars.get(lit.var).copied() else {
        return Err(CpsatError::BackendFailed(format!(
            "literal references non-binary variable {}",
            lit.var
        )));
    };
    Ok(if lit.negated { bv.negated() } else { bv })
}

#[cfg(feature = "ortools")]
fn attach_enforcement(
    cp: &mut cpsat_rs::model::CpModel,
    enfs: &[BoolLit],
    bool_vars: &[Option<cpsat_rs::vars::BoolVar>],
) -> Result<(), CpsatError> {
    if enfs.is_empty() {
        return Ok(());
    }
    let mut raw_lits = Vec::with_capacity(enfs.len());
    for &lit in enfs {
        raw_lits.push(resolve_bool_lit(lit, bool_vars)?.index());
    }
    if let Some(last) = cp.raw_proto_mut().constraints.last_mut() {
        last.enforcement_literal = raw_lits;
    }
    Ok(())
}

#[cfg(feature = "ortools")]
impl ExactSolverBackend for OrToolsBackend {
    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
        use cpsat_rs::prelude::*;

        let mut cp = CpModel::new();
        let mut cp_vars = Vec::with_capacity(model.vars.len());
        let mut bool_vars: Vec<Option<BoolVar>> = Vec::with_capacity(model.vars.len());
        for (i, &spec) in model.vars.iter().enumerate() {
            match spec {
                VarSpec::Binary => {
                    let bv = cp.new_bool_var(format!("b{i}"));
                    cp_vars.push(bv.as_int_var());
                    bool_vars.push(Some(bv));
                }
                VarSpec::Int { lb, ub } => {
                    if lb > ub {
                        return Ok(SolveOutput {
                            status: SolveStatus::ModelInvalid,
                            values: Vec::new(),
                            best_bound: None,
                            diagnostic: Some(format!("invalid integer domain [{lb}, {ub}]")),
                        });
                    }
                    cp_vars.push(cp.new_int_var(lb..=ub, format!("i{i}")));
                    bool_vars.push(None);
                }
            }
        }

        for c in &model.constraints {
            if c.terms.is_empty() {
                let violated = (c.lb != i64::MIN && 0 < c.lb) || (c.ub != i64::MAX && 0 > c.ub);
                if violated {
                    if c.only_enforce_if.is_empty() {
                        return Ok(SolveOutput {
                            status: SolveStatus::Infeasible,
                            values: Vec::new(),
                            best_bound: None,
                            diagnostic: None,
                        });
                    }
                    let mut neg_lits = Vec::with_capacity(c.only_enforce_if.len());
                    for &lit in &c.only_enforce_if {
                        neg_lits.push(resolve_bool_lit(lit, &bool_vars)?.negated());
                    }
                    cp.add_bool_or(&neg_lits);
                }
                continue;
            }
            let vars: Vec<IntVar> = c.terms.iter().map(|&(v, _)| cp_vars[v]).collect();
            let coeffs: Vec<i64> = c.terms.iter().map(|&(_, coef)| coef).collect();
            let expr = LinearExpr::weighted_sum(&vars, &coeffs);
            if c.lb == c.ub {
                cp.add(expr.eq(c.lb));
            } else if c.lb == i64::MIN {
                cp.add(expr.le(c.ub));
            } else if c.ub == i64::MAX {
                cp.add(expr.ge(c.lb));
            } else {
                cp.add(expr.between(c.lb, c.ub));
            }
            attach_enforcement(&mut cp, &c.only_enforce_if, &bool_vars)?;
        }

        let mut cp_intervals = Vec::with_capacity(model.intervals.len());
        for (i, iv) in model.intervals.iter().enumerate() {
            let st = to_cpsat_linear(&iv.start, &cp_vars);
            let sz = to_cpsat_linear(&iv.size, &cp_vars);
            let en = to_cpsat_linear(&iv.end, &cp_vars);
            let handle = if let Some(pres) = iv.presence {
                let bv = resolve_bool_lit(pres, &bool_vars)?;
                cp.new_optional_interval_var(st, sz, en, bv, format!("oiv{i}"))
            } else {
                cp.new_interval_var(st, sz, en, format!("iv{i}"))
            };
            cp_intervals.push(handle);
        }

        for g in &model.globals {
            match g {
                GlobalConstraintSpec::BoolOr {
                    literals,
                    only_enforce_if,
                } => {
                    let mut lits = Vec::with_capacity(literals.len());
                    for &lit in literals {
                        lits.push(resolve_bool_lit(lit, &bool_vars)?);
                    }
                    cp.add_bool_or(&lits);
                    attach_enforcement(&mut cp, only_enforce_if, &bool_vars)?;
                }
                GlobalConstraintSpec::AllDifferent {
                    vars,
                    only_enforce_if,
                } => {
                    let vs: Vec<IntVar> = vars.iter().map(|&v| cp_vars[v]).collect();
                    cp.add_all_different(&vs);
                    attach_enforcement(&mut cp, only_enforce_if, &bool_vars)?;
                }
                GlobalConstraintSpec::MaxEquality {
                    target,
                    vars,
                    only_enforce_if,
                } => {
                    let vs: Vec<IntVar> = vars.iter().map(|&v| cp_vars[v]).collect();
                    cp.add_max_equality(cp_vars[*target], &vs);
                    attach_enforcement(&mut cp, only_enforce_if, &bool_vars)?;
                }
                GlobalConstraintSpec::Cumulative {
                    intervals,
                    demands,
                    capacity,
                    only_enforce_if,
                } => {
                    let ivs: Vec<IntervalVar> =
                        intervals.iter().map(|&idx| cp_intervals[idx]).collect();
                    let dems: Vec<LinearExpr> = demands
                        .iter()
                        .map(|d| to_cpsat_linear(d, &cp_vars))
                        .collect();
                    let cap = to_cpsat_linear(capacity, &cp_vars);
                    cp.add_cumulative(&ivs, &dems, cap);
                    attach_enforcement(&mut cp, only_enforce_if, &bool_vars)?;
                }
            }
        }

        if !model.obj_coeffs.is_empty() {
            let vars: Vec<IntVar> = model.obj_coeffs.iter().map(|&(v, _)| cp_vars[v]).collect();
            let coeffs: Vec<i64> = model.obj_coeffs.iter().map(|&(_, coef)| coef).collect();
            cp.minimize(LinearExpr::weighted_sum(&vars, &coeffs));
        }

        if !model.hints.is_empty() {
            let mut hint_map = HashMap::with_capacity(model.hints.len());
            for &(v, val) in &model.hints {
                if v < cp_vars.len() {
                    hint_map.insert(v, val);
                }
            }
            let mut entries: Vec<(usize, i64)> = hint_map.into_iter().collect();
            entries.sort_unstable_by_key(|&(v, _)| v);
            for (v, val) in entries {
                cp.add_hint(cp_vars[v], val);
            }
        }

        let seed_i32 = (cfg.seed & 0x7FFF_FFFF).cast_signed();
        let mut params = SatParameters::default()
            .with_max_time(cfg.time_limit_secs.max(0.01))
            .with_num_workers(i32::try_from(cfg.num_workers.max(1)).unwrap_or(1))
            .with_random_seed(seed_i32);
        if cfg.stop_after_first_solution {
            params.stop_after_first_solution = Some(true);
        }

        let resp = CpSolver::solve_with_params(&cp, &params)
            .map_err(|e| CpsatError::BackendFailed(format!("ortools solve error: {e}")))?;

        match resp.status() {
            CpSolverStatus::ModelInvalid => {
                let info = resp.raw_proto().solution_info.clone();
                let diagnostic = if info.is_empty() {
                    "OR-Tools returned MODEL_INVALID".to_owned()
                } else {
                    info
                };
                return Ok(SolveOutput {
                    status: SolveStatus::ModelInvalid,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: Some(diagnostic),
                });
            }
            CpSolverStatus::Infeasible => {
                return Ok(SolveOutput {
                    status: SolveStatus::Infeasible,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: None,
                });
            }
            CpSolverStatus::Unknown => {
                return Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
                    diagnostic: None,
                });
            }
            CpSolverStatus::Optimal | CpSolverStatus::Feasible => {}
        }

        let status = if resp.status() == CpSolverStatus::Optimal {
            SolveStatus::Optimal
        } else {
            SolveStatus::Feasible
        };
        let values: Vec<i64> = cp_vars.iter().map(|&v| resp.value(v)).collect();
        if !model.verify_solution(&values) {
            return Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
                diagnostic: Some("OR-Tools solution failed local model verification".to_owned()),
            });
        }
        Ok(SolveOutput {
            status,
            values,
            best_bound: Some(resp.best_bound()),
            diagnostic: None,
        })
    }
}
