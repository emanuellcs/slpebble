//! Verified Value-DAG builder, offset-binary synthesis fallback, and 48-register finalizer.

use std::time::Instant;

use hashbrown::HashMap;
use slpebble_core::{
    CandidateDag, MAX_CELL_BYTES, MAX_INSTRUCTIONS, NodeId, Op, Puzzle, ValueDag, checked_apply,
    verify_program,
};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, PathStep, SynthesizedPath, TargetScratch, U64BuildHasher,
    b1_single, build_frontiers, search_target,
};
use slpebble_pebble::canonicalize_pebble_safe;

/// Incremental DAG constructor keeping O(1) value deduplication and checked arithmetic.
#[derive(Clone)]
pub struct DagBuilder<'a> {
    /// Target puzzle specification.
    pub puzzle: &'a Puzzle,
    /// Underlying SSA Value-DAG.
    pub dag: ValueDag,
    /// Mapping from value to its defining [`NodeId`].
    pub val_to_id: HashMap<u64, NodeId, U64BuildHasher>,
    /// Chronological list of distinct values present in `dag`.
    pub pool: Vec<u64>,
    /// Optional cached value of `1` once materialized.
    unit_val_ready: bool,
    start_instant: Instant,
}

impl<'a> DagBuilder<'a> {
    /// Initializes a builder seeded with deduplicated `starting_values`.
    #[must_use]
    pub fn new(puzzle: &'a Puzzle) -> Self {
        let (dag, core_map) = ValueDag::with_roots(puzzle);
        let mut val_to_id =
            HashMap::with_capacity_and_hasher(core_map.len().max(64), U64BuildHasher::default());
        let mut pool = Vec::with_capacity(64);
        for (&val, &id) in &core_map {
            val_to_id.insert(val, id);
            pool.push(val);
        }
        pool.sort_unstable();
        let unit_val_ready = val_to_id.contains_key(&1);
        Self {
            puzzle,
            dag,
            val_to_id,
            pool,
            unit_val_ready,
            start_instant: Instant::now(),
        }
    }

    /// Returns `true` when `val` is already available in the DAG.
    #[inline]
    #[must_use]
    pub fn contains(&self, val: u64) -> bool {
        self.val_to_id.contains_key(&val)
    }

    /// Current operation count (`NodeKind::Op` count).
    #[inline]
    #[must_use]
    pub fn op_count(&self) -> usize {
        self.dag.op_count()
    }

    /// Applies `(left_val op right_val)` if legal under `value_limit`, returning the output value.
    pub fn try_apply(&mut self, op: Op, left_val: u64, right_val: u64) -> Option<u64> {
        let left_id = *self.val_to_id.get(&left_val)?;
        let right_id = *self.val_to_id.get(&right_val)?;
        let out = checked_apply(op, left_val, right_val, self.puzzle.value_limit)?;
        if self.val_to_id.contains_key(&out) {
            return Some(out);
        }
        let out_id = self.dag.push_op(out, op, left_id, right_id);
        self.val_to_id.insert(out, out_id);
        self.pool.push(out);
        if out == 1 {
            self.unit_val_ready = true;
        }
        Some(out)
    }

    /// Applies a single verified `PathStep`.
    pub fn apply_step(&mut self, step: PathStep) -> bool {
        self.try_apply(step.op, step.left, step.right) == Some(step.out)
    }

    /// Appends all steps in `path`, verifying that `path.target` ends up present.
    pub fn apply_path(&mut self, path: &SynthesizedPath) -> bool {
        for &step in &path.steps {
            if !self.apply_step(step) {
                return false;
            }
        }
        self.contains(path.target)
    }

    /// Ensures `1` is present in the DAG via `s / s` when missing from `starting_values`.
    pub fn ensure_unit(&mut self) -> bool {
        if self.unit_val_ready || self.contains(1) {
            self.unit_val_ready = true;
            return true;
        }
        if let Some(&root_s) = self.puzzle.starting_values.first()
            && self.try_apply(Op::Div, root_s, root_s) == Some(1)
        {
            self.unit_val_ready = true;
            return true;
        }
        false
    }

    /// Checks whether `goal` can be produced in one legal operation from existing nodes.
    #[must_use]
    pub fn find_one_step_to(&self, goal: u64) -> Option<PathStep> {
        let limit = self.puzzle.value_limit;
        if goal == 0 || goal > limit || self.contains(goal) {
            return None;
        }
        for &p_val in &self.pool {
            if p_val <= limit - p_val
                && p_val + p_val == goal
                && checked_apply(Op::Add, p_val, p_val, limit) == Some(goal)
            {
                return Some(PathStep {
                    op: Op::Add,
                    left: p_val,
                    right: p_val,
                    out: goal,
                });
            }
            if p_val > 1
                && p_val <= limit / p_val
                && p_val * p_val == goal
                && checked_apply(Op::Mul, p_val, p_val, limit) == Some(goal)
            {
                return Some(PathStep {
                    op: Op::Mul,
                    left: p_val,
                    right: p_val,
                    out: goal,
                });
            }
            for (u_val, op, u_is_left) in b1_single(goal, p_val, limit) {
                if self.contains(u_val) {
                    let (left, right) = if u_is_left {
                        (u_val, p_val)
                    } else {
                        (p_val, u_val)
                    };
                    return Some(PathStep {
                        op,
                        left,
                        right,
                        out: goal,
                    });
                }
            }
        }
        None
    }

    /// Synthesizes any integer `goal in 1..=value_limit` safely without transient overshoots.
    ///
    /// Uses 1-step checks, optional recursive nearest-anchor offset or division scaling, and falls
    /// back to MSB-to-LSB binary Horner accumulation whenever shorter paths do not apply.
    pub fn synthesize_value_safe(&mut self, goal: u64, recursion_depth: u8) -> bool {
        if self.contains(goal) {
            return true;
        }
        if goal == 0 || goal > self.puzzle.value_limit {
            return false;
        }
        if let Some(step) = self.find_one_step_to(goal) {
            return self.apply_step(step);
        }
        if !self.ensure_unit() {
            return false;
        }
        if self.contains(goal) {
            return true;
        }

        // Try shallow offset from nearest existing value or scaled factor before binary Horner.
        if recursion_depth < 3 {
            let mut best_anchor: Option<(u64, u64)> = None;
            for &existing in &self.pool {
                if existing == 1 {
                    continue;
                }
                let diff = existing.abs_diff(goal);
                if diff > 0
                    && diff <= (goal >> 3).max(64)
                    && best_anchor.is_none_or(|(_, best_d)| diff < best_d)
                {
                    best_anchor = Some((existing, diff));
                }
            }
            if let Some((anchor, diff)) = best_anchor
                && diff < goal
                && self.synthesize_value_safe(diff, recursion_depth + 1)
            {
                let op = if goal > anchor { Op::Add } else { Op::Sub };
                if self.try_apply(op, anchor, diff) == Some(goal) {
                    return true;
                }
            }
        }

        // Pure Horner MSB-to-LSB doubling + 1 keeps intermediate pressure tiny and <= goal <= V.
        let bit_len = 64 - goal.leading_zeros();
        let mut acc = 1u64;
        for shift in (0..(bit_len.saturating_sub(1))).rev() {
            let Some(doubled) = self.try_apply(Op::Add, acc, acc) else {
                return false;
            };
            acc = doubled;
            if ((goal >> shift) & 1) == 1 {
                let Some(inc) = self.try_apply(Op::Add, acc, 1) else {
                    return false;
                };
                acc = inc;
            }
        }
        self.contains(goal)
    }

    /// Completes the specified `targets` slice using `fast_repair` MITM (avoiding redundant frontier
    /// rebuilds across consecutive misses) followed by safe offset-binary synthesis.
    pub fn finish_targets(
        &mut self,
        targets: &[u64],
        mitm_pool_cap: usize,
        scratch: &mut FrontierScratch,
        tscratch: &mut TargetScratch,
    ) -> bool {
        let mut missing: Vec<u64> = targets
            .iter()
            .copied()
            .filter(|&t| t >= 1 && t <= self.puzzle.value_limit && !self.contains(t))
            .collect();
        if missing.is_empty() {
            return true;
        }

        // Prefer lower-magnitude targets first so earlier targets can assist larger ones.
        missing.sort_unstable();
        missing.dedup();
        let fast_cfg = MitmConfig::fast_repair();
        let mut frontier_ready = false;
        let mut misses_since_rebuild = 0usize;

        for &target in &missing {
            if self.contains(target) {
                continue;
            }
            if let Some(step) = self.find_one_step_to(target)
                && self.apply_step(step)
            {
                frontier_ready = false;
                continue;
            }
            if !self.pool.is_empty() && (!frontier_ready || misses_since_rebuild >= 4) {
                let cap = mitm_pool_cap.min(38);
                if self.pool.len() <= cap {
                    build_frontiers(&self.pool, self.puzzle.value_limit, scratch);
                } else {
                    let sub = compact_entropy_pool(&self.pool, self.puzzle.value_limit, 34);
                    build_frontiers(&sub, self.puzzle.value_limit, scratch);
                }
                frontier_ready = true;
                misses_since_rebuild = 0;
            }
            if frontier_ready
                && let Some(path) = search_target(scratch, target, &fast_cfg, tscratch)
                && self.apply_path(&path)
            {
                frontier_ready = false;
                continue;
            }
            misses_since_rebuild += 1;
            if !self.synthesize_value_safe(target, 0) {
                return false;
            }
        }
        missing.iter().all(|&t| self.contains(t))
    }

    /// Completes any remaining puzzle targets using [`DagBuilder::finish_targets`].
    pub fn finish_remaining_targets(
        &mut self,
        mitm_pool_cap: usize,
        scratch: &mut FrontierScratch,
        tscratch: &mut TargetScratch,
    ) -> bool {
        let required = self.puzzle.required_targets();
        self.finish_targets(&required, mitm_pool_cap, scratch, tscratch)
    }

    /// Canonicalizes, pebbling-checks, replay-verifies, and wraps the DAG into a [`CandidateDag`].
    #[must_use]
    pub fn finalize(mut self, provenance: &str) -> Option<CandidateDag> {
        let pebble_res = canonicalize_pebble_safe(self.puzzle, &mut self.dag).ok()?;
        let (program, peak_regs) = pebble_res.into_program()?;
        if program.len() > MAX_INSTRUCTIONS {
            return None;
        }
        let json = program.to_json_string().ok()?;
        if json.len() > MAX_CELL_BYTES {
            return None;
        }
        verify_program(self.puzzle, &program).ok()?;
        Some(CandidateDag {
            dag: self.dag,
            program,
            peak_regs,
            provenance: provenance.to_owned(),
            discovery_cost_sec: self.start_instant.elapsed().as_secs_f64(),
        })
    }
}

/// Selects up to `max_len` scale-diverse representatives preserving `1` and smallest/largest scales.
#[must_use]
pub fn compact_entropy_pool(pool: &[u64], value_limit: u64, max_len: usize) -> Vec<u64> {
    if pool.len() <= max_len {
        return pool.to_vec();
    }
    let mut bucket_best: [Option<u64>; 64] = [None; 64];
    for &val in pool {
        if val == 0 || val > value_limit {
            continue;
        }
        let b = (64 - val.leading_zeros()).min(63) as usize;
        if bucket_best[b].is_none() {
            bucket_best[b] = Some(val);
        }
    }
    let mut out = Vec::with_capacity(max_len);
    for val in bucket_best.into_iter().flatten() {
        if out.len() < max_len {
            out.push(val);
        }
    }
    for &val in pool {
        if out.len() >= max_len {
            break;
        }
        if val > 0 && val <= value_limit && !out.contains(&val) {
            out.push(val);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}
