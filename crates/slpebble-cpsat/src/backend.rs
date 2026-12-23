//! Generic integer optimization IR and interchangeable exact solver backends.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::Duration;

use hashbrown::HashMap;
use serde::{Deserialize, Serialize};

use crate::error::CpsatError;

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

/// Linear constraint `lb <= sum_k coeff_k * var_k <= ub`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintSpec {
    /// Coalesced `(var_idx, coeff)` pairs with non-zero coefficients.
    pub terms: Vec<(usize, i64)>,
    /// Inclusive lower bound (`i64::MIN` for open lower side).
    pub lb: i64,
    /// Inclusive upper bound (`i64::MAX` for open upper side).
    pub ub: i64,
}

/// Generic minimization MILP / CP-SAT model passed to [`ExactSolverBackend`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExactModel {
    /// Variables in allocation order.
    pub vars: Vec<VarSpec>,
    /// Linear constraints.
    pub constraints: Vec<ConstraintSpec>,
    /// Minimization linear objective terms `(var_idx, coeff)`.
    pub obj_coeffs: Vec<(usize, i64)>,
    /// Optional incumbent hint `(var_idx, value)` pairs.
    pub hints: Vec<(usize, i64)>,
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

    /// Adds `lb <= sum_i coeff_i * var_i <= ub`, coalescing duplicate variable terms.
    pub fn add_constraint(
        &mut self,
        terms: impl IntoIterator<Item = (usize, i64)>,
        lb: i64,
        ub: i64,
    ) {
        if lb == i64::MIN && ub == i64::MAX {
            return;
        }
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
        self.constraints.push(ConstraintSpec {
            terms: coalesced,
            lb,
            ub,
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

    /// Verifies in `i128` that `values` satisfies every variable bound and constraint row.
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
            let mut sum: i128 = 0;
            for &(v, coeff) in &c.terms {
                sum += i128::from(coeff) * i128::from(values[v]);
            }
            if c.lb != i64::MIN && sum < i128::from(c.lb) {
                return false;
            }
            if c.ub != i64::MAX && sum > i128::from(c.ub) {
                return false;
            }
        }
        true
    }
}

/// Time, thread, and seed settings passed to [`ExactSolverBackend`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct SolveConfig {
    /// Wall-clock solver timeout in seconds.
    pub time_limit_secs: f64,
    /// Number of parallel search workers (`>= 1`).
    pub num_workers: usize,
    /// Deterministic PRNG seed.
    pub seed: u32,
}

impl Default for SolveConfig {
    fn default() -> Self {
        Self {
            time_limit_secs: 5.0,
            num_workers: 4,
            seed: 42,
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
}

/// Selects the underlying solver engine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum BackendChoice {
    /// Pure-Rust default MILP branch-and-bound solver (`microlp`).
    #[default]
    Microlp,
    /// Pure-Rust lazy clause generation CP-SAT solver (`pumpkin-solver`).
    Pumpkin,
    /// External command subprocess speaking JSON `{ model, config }` -> `SolveOutput`.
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
                    })
                }
                Err(_) => Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
                }),
            },
            Err(LpError::Infeasible) => Ok(SolveOutput {
                status: SolveStatus::Infeasible,
                values: Vec::new(),
                best_bound: None,
            }),
            Err(LpError::Unbounded) => Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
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

        // Guard against huge MILP relaxations better handled by Microlp or OR-Tools.
        if model.vars.len() > 4_000 {
            return Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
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
                    })
                }
                SatisfactionResult::Unsatisfiable(_, _, _) => Ok(SolveOutput {
                    status: SolveStatus::Infeasible,
                    values: Vec::new(),
                    best_bound: None,
                }),
                SatisfactionResult::Unknown(_, _, _) => Ok(SolveOutput {
                    status: SolveStatus::Unknown,
                    values: Vec::new(),
                    best_bound: None,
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
                    });
                }
                Ok(SolveOutput {
                    status: SolveStatus::Optimal,
                    values,
                    best_bound: Some(obj),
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
                    });
                }
                Ok(SolveOutput {
                    status: SolveStatus::Feasible,
                    values,
                    best_bound: None,
                })
            }
            OptimisationResult::Unsatisfiable => Ok(SolveOutput {
                status: SolveStatus::Infeasible,
                values: Vec::new(),
                best_bound: None,
            }),
            OptimisationResult::Unknown => Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
            }),
        }
    }
}

#[derive(Serialize)]
struct SubprocessPayload<'a> {
    model: &'a ExactModel,
    config: &'a SolveConfig,
}

/// External subprocess solver speaking JSON `{ model, config }` -> `SolveOutput` over stdio.
#[derive(Clone, Debug)]
pub struct SubprocessBackend {
    cmd: Vec<String>,
}

impl SubprocessBackend {
    /// Creates a backend invoking `cmd[0]` with arguments `cmd[1..]`.
    #[must_use]
    pub const fn new(cmd: Vec<String>) -> Self {
        Self { cmd }
    }
}

impl ExactSolverBackend for SubprocessBackend {
    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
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

        let payload = serde_json::to_vec(&SubprocessPayload { model, config: cfg })?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(&payload)?;
        }

        let mut stdout_buf = Vec::new();
        if let Some(mut stdout) = child.stdout.take() {
            stdout.read_to_end(&mut stdout_buf)?;
        }
        let status = child.wait()?;
        if !status.success() {
            let mut err_buf = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err_buf);
            }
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
}

/// Native Google OR-Tools C++ CP-SAT backend compiled behind `--features ortools`.
#[cfg(feature = "ortools")]
#[derive(Clone, Copy, Debug, Default)]
pub struct OrToolsBackend;

#[cfg(feature = "ortools")]
impl ExactSolverBackend for OrToolsBackend {
    fn solve(&self, model: &ExactModel, cfg: &SolveConfig) -> Result<SolveOutput, CpsatError> {
        use cpsat_rs::prelude::*;

        let mut cp = CpModel::new();
        let mut cp_vars = Vec::with_capacity(model.vars.len());
        for (i, &spec) in model.vars.iter().enumerate() {
            let v = match spec {
                VarSpec::Binary => cp.new_bool_var(format!("b{i}")).as_int_var(),
                VarSpec::Int { lb, ub } => cp.new_int_var(lb..=ub, format!("i{i}")),
            };
            cp_vars.push(v);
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
                    });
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
        let params = SatParameters::default()
            .with_max_time(cfg.time_limit_secs.max(0.01))
            .with_num_workers(i32::try_from(cfg.num_workers.max(1)).unwrap_or(1))
            .with_random_seed(seed_i32);

        let resp = CpSolver::solve_with_params(&cp, &params)
            .map_err(|e| CpsatError::BackendFailed(format!("ortools solve error: {e}")))?;

        let status = match resp.status() {
            CpSolverStatus::Optimal => SolveStatus::Optimal,
            CpSolverStatus::Feasible => SolveStatus::Feasible,
            CpSolverStatus::Infeasible => SolveStatus::Infeasible,
            CpSolverStatus::Unknown | CpSolverStatus::ModelInvalid => SolveStatus::Unknown,
        };

        if !status.is_feasible() {
            return Ok(SolveOutput {
                status,
                values: Vec::new(),
                best_bound: None,
            });
        }

        let values: Vec<i64> = cp_vars.iter().map(|&v| resp.value(v)).collect();
        if !model.verify_solution(&values) {
            return Ok(SolveOutput {
                status: SolveStatus::Unknown,
                values: Vec::new(),
                best_bound: None,
            });
        }
        Ok(SolveOutput {
            status,
            values,
            best_bound: Some(resp.best_bound()),
        })
    }
}
