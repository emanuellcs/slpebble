//! Verified Value-DAG builder, offset-binary synthesis fallback, and 48-register finalizer.

use std::time::Instant;

use hashbrown::{HashMap, HashSet};
use slpebble_core::{
    CandidateDag, MAX_CELL_BYTES, MAX_INSTRUCTIONS, NodeId, NodeKind, Op, Puzzle, ValueDag,
    checked_apply, verify_program,
};
use slpebble_mitm_cpu::{
    FrontierScratch, MitmConfig, PathStep, SynthesizedPath, TargetScratch, U64BuildHasher,
    b1_single, build_frontiers, search_target,
};
use slpebble_num::{enumerate_divisors_into, factor_into, is_prime_u64, isqrt_u64};
use slpebble_pebble::{PebbleResult, canonicalize_pebble_safe, rematerialize_bottleneck};
use smallvec::SmallVec;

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

    /// Appends all steps in `path` atomically, verifying legality and target production upfront.
    pub fn apply_path(&mut self, path: &SynthesizedPath) -> bool {
        let limit = self.puzzle.value_limit;
        let mut produced: SmallVec<[u64; 16]> = SmallVec::new();
        for &step in &path.steps {
            let has_left = self.contains(step.left) || produced.contains(&step.left);
            let has_right = self.contains(step.right) || produced.contains(&step.right);
            if !has_left
                || !has_right
                || checked_apply(step.op, step.left, step.right, limit) != Some(step.out)
            {
                return false;
            }
            if !self.contains(step.out) && !produced.contains(&step.out) {
                produced.push(step.out);
            }
        }
        if !self.contains(path.target) && !produced.contains(&path.target) {
            return false;
        }
        for &step in &path.steps {
            if !self.apply_step(step) {
                return false;
            }
        }
        self.contains(path.target)
    }

    /// Selects up to `max_len` scale-diverse pool items preserving `1`, roots, largest anchors,
    /// and highest-fanout DAG hubs.
    #[must_use]
    pub fn compact_pool(&self, max_len: usize) -> Vec<u64> {
        let mut fanout: HashMap<u64, u32, U64BuildHasher> =
            HashMap::with_capacity_and_hasher(self.dag.nodes.len(), U64BuildHasher::default());
        for node in &self.dag.nodes {
            if let NodeKind::Op { left, right, .. } = node.kind {
                let lval = self.dag.nodes[left.index()].val;
                let rval = self.dag.nodes[right.index()].val;
                *fanout.entry(lval).or_default() += 1;
                if rval != lval {
                    *fanout.entry(rval).or_default() += 1;
                }
            }
        }
        compact_entropy_pool_weighted(
            &self.pool,
            self.puzzle.value_limit,
            max_len,
            &self.puzzle.starting_values,
            Some(&fanout),
        )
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

        // Compare quotient-remainder, Pollard-Rho factoring, and nearest additive offsets against
        // exact binary Horner cost before falling back to MSB-to-LSB doubling.
        let horner_cost = |val: u64| -> u32 {
            if val <= 1 {
                return 0;
            }
            let bl = 64 - val.leading_zeros();
            bl.saturating_sub(1) + val.count_ones().saturating_sub(1)
        };
        let est_cost = |val: u64| -> u32 {
            if val == 0 || self.contains(val) {
                return 0;
            }
            if self.pool.len() <= 64 && self.find_one_step_to(val).is_some() {
                return 1;
            }
            horner_cost(val)
        };

        if recursion_depth < 3 && goal > 2 {
            #[derive(Clone, Copy)]
            enum DecompPlan {
                Offset {
                    anchor: u64,
                    diff: u64,
                    op: Op,
                },
                QuotRem {
                    m: u64,
                    q: u64,
                    rem: u64,
                    rem_op: Op,
                },
                Product {
                    a: u64,
                    b: u64,
                },
            }

            let limit = self.puzzle.value_limit;
            let base_horner = horner_cost(goal);
            let mut best_cost = base_horner;
            let mut best_plan: Option<DecompPlan> = None;

            // (a) Nearest additive offsets |goal - existing| (capped to closest 64 anchors).
            let mut offset_cands: SmallVec<[(u64, u64); 64]> = SmallVec::new();
            for &existing in &self.pool {
                if existing == 1 {
                    continue;
                }
                let diff = existing.abs_diff(goal);
                if diff > 0 && diff < goal && diff <= (goal >> 1).max(64) {
                    offset_cands.push((diff, existing));
                }
            }
            if offset_cands.len() > 64 {
                offset_cands.select_nth_unstable_by_key(64, |&(diff, _)| diff);
                offset_cands.truncate(64);
            }
            for (diff, existing) in offset_cands {
                let cost = est_cost(diff).saturating_add(1);
                if cost < best_cost {
                    best_cost = cost;
                    best_plan = Some(DecompPlan::Offset {
                        anchor: existing,
                        diff,
                        op: if goal > existing { Op::Add } else { Op::Sub },
                    });
                }
            }

            // (b) Quotient-remainder splits r = q * m +- rem using stratified pool anchors.
            let root_g = isqrt_u64(goal);
            let mut qr_anchors: Vec<u64> = self
                .pool
                .iter()
                .copied()
                .filter(|&m| m >= 2 && m < goal)
                .collect();
            qr_anchors.sort_unstable_by_key(|&m| m.abs_diff(root_g));
            qr_anchors.truncate(24);
            for &m in self.pool.iter().rev().take(8) {
                if m >= 2 && m < goal && !qr_anchors.contains(&m) {
                    qr_anchors.push(m);
                }
            }

            for m in qr_anchors {
                let q0 = goal / m;
                let r0 = goal % m;
                if q0 >= 1 && q0 < goal {
                    if r0 == 0 {
                        let cost = est_cost(q0).saturating_add(1);
                        if cost < best_cost {
                            best_cost = cost;
                            best_plan = Some(DecompPlan::Product { a: q0, b: m });
                        }
                    } else if r0 < goal {
                        let cost = est_cost(q0).saturating_add(est_cost(r0)).saturating_add(2);
                        if cost < best_cost {
                            best_cost = cost;
                            best_plan = Some(DecompPlan::QuotRem {
                                m,
                                q: q0,
                                rem: r0,
                                rem_op: Op::Add,
                            });
                        }
                    }
                }
                let q1 = q0 + 1;
                if r0 > 0
                    && q1 < goal
                    && let Some(prod1) = checked_apply(Op::Mul, q1, m, limit)
                {
                    let rem1 = prod1 - goal;
                    if rem1 > 0 && rem1 < goal {
                        let cost = est_cost(q1)
                            .saturating_add(est_cost(rem1))
                            .saturating_add(2);
                        if cost < best_cost {
                            best_cost = cost;
                            best_plan = Some(DecompPlan::QuotRem {
                                m,
                                q: q1,
                                rem: rem1,
                                rem_op: Op::Sub,
                            });
                        }
                    }
                }
            }

            // (c) Pollard-Rho factoring for smooth or semi-smooth composites.
            if recursion_depth < 2 && goal > 64 && !is_prime_u64(goal) {
                let mut facs = Vec::with_capacity(16);
                let mut fscratch = Vec::with_capacity(16);
                let mut divs = Vec::with_capacity(64);
                factor_into(goal, &mut facs, &mut fscratch);
                enumerate_divisors_into(goal, &facs, 2, root_g, 64, &mut divs);
                for d in divs {
                    let q = goal / d;
                    if q >= 2 && q < goal && d < goal {
                        let cost = est_cost(d).saturating_add(est_cost(q)).saturating_add(1);
                        if cost < best_cost {
                            best_cost = cost;
                            best_plan = Some(DecompPlan::Product { a: d, b: q });
                        }
                    }
                }
            }

            if let Some(plan) = best_plan {
                match plan {
                    DecompPlan::Offset { anchor, diff, op } => {
                        if self.synthesize_value_safe(diff, recursion_depth + 1)
                            && self.try_apply(op, anchor, diff) == Some(goal)
                        {
                            return true;
                        }
                    }
                    DecompPlan::Product { a, b } => {
                        if self.synthesize_value_safe(a, recursion_depth + 1)
                            && self.synthesize_value_safe(b, recursion_depth + 1)
                            && self.try_apply(Op::Mul, a, b) == Some(goal)
                        {
                            return true;
                        }
                    }
                    DecompPlan::QuotRem { m, q, rem, rem_op } => {
                        if self.synthesize_value_safe(q, recursion_depth + 1)
                            && self.synthesize_value_safe(rem, recursion_depth + 1)
                            && let Some(prod) = self.try_apply(Op::Mul, q, m)
                            && self.try_apply(rem_op, prod, rem) == Some(goal)
                        {
                            return true;
                        }
                    }
                }
                if self.contains(goal) {
                    return true;
                }
            }
        }

        self.synthesize_binary_horner(goal)
    }

    /// Synthesizes `goal in 1..=value_limit` strictly via MSB-to-LSB binary Horner accumulation
    /// (`acc + acc` and `+ 1`), avoiding cross-pool dependencies for tight register stability.
    pub fn synthesize_binary_horner(&mut self, goal: u64) -> bool {
        if self.contains(goal) {
            return true;
        }
        if goal == 0 || goal > self.puzzle.value_limit || !self.ensure_unit() {
            return false;
        }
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
    /// rebuilds across consecutive misses) followed by upgraded decomposition synthesis.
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
        let mut fast_cfg = MitmConfig::fast_repair();
        fast_cfg.max_b1_factorizations = 8;
        let mut frontier_ready = false;
        let mut misses_since_rebuild = 0usize;
        let cap = mitm_pool_cap.clamp(1, 34);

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
                if self.pool.len() <= cap {
                    build_frontiers(&self.pool, self.puzzle.value_limit, scratch);
                } else {
                    let sub = self.compact_pool(cap);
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

    /// Canonicalizes, pebbling-checks (with Tier 2B rematerialization escalation), replay-verifies,
    /// and wraps the DAG into a [`CandidateDag`].
    #[must_use]
    pub fn finalize(mut self, provenance: &str) -> Option<CandidateDag> {
        let mut pebble_res = canonicalize_pebble_safe(self.puzzle, &mut self.dag).ok()?;
        if let PebbleResult::Infeasible { peak_regs, .. } = pebble_res
            && usize::from(peak_regs) <= slpebble_core::MAX_REGS + 4
            && self.dag.op_count() <= 800
            && let Ok((split_dag, res)) = rematerialize_bottleneck(self.puzzle, &self.dag, None, 3)
            && res.is_feasible()
        {
            self.dag = split_dag;
            pebble_res = res;
        }
        let (program, peak_regs) = pebble_res.into_program()?;
        if program.len() > MAX_INSTRUCTIONS || program.compact_json_len() > MAX_CELL_BYTES {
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

/// Selects up to `max_len` scale-diverse representatives stratified evenly across all populated
/// bit-buckets while preserving `1`, pinned roots, largest anchors, and highest-fanout hubs.
#[must_use]
pub fn compact_entropy_pool_weighted(
    pool: &[u64],
    value_limit: u64,
    max_len: usize,
    pinned: &[u64],
    fanout: Option<&HashMap<u64, u32, U64BuildHasher>>,
) -> Vec<u64> {
    if max_len == 0 {
        return Vec::new();
    }
    let mut valid: Vec<u64> = pool
        .iter()
        .copied()
        .filter(|&v| v > 0 && v <= value_limit)
        .collect();
    valid.sort_unstable();
    valid.dedup();
    if valid.len() <= max_len {
        return valid;
    }

    let mut out = Vec::with_capacity(max_len);
    let mut selected: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(max_len * 2, U64BuildHasher::default());

    let push_unique =
        |out: &mut Vec<u64>, selected: &mut HashSet<u64, U64BuildHasher>, val: u64| -> bool {
            if out.len() < max_len
                && val >= 1
                && val <= value_limit
                && valid.binary_search(&val).is_ok()
                && selected.insert(val)
            {
                out.push(val);
                true
            } else {
                false
            }
        };

    // Reserve 1 and pinned roots (up to max_len / 4).
    push_unique(&mut out, &mut selected, 1);
    let pin_cap = (max_len / 4).max(1);
    let mut pinned_added = 0usize;
    for &r in pinned {
        if pinned_added >= pin_cap {
            break;
        }
        if push_unique(&mut out, &mut selected, r) {
            pinned_added += 1;
        }
    }

    // Reserve top-k largest values so high-scale targets remain reachable without silent >2^36 eviction.
    let anchor_k = (max_len / 6).clamp(2, 6);
    for &val in valid.iter().rev().take(anchor_k) {
        push_unique(&mut out, &mut selected, val);
    }

    // Reserve top-k highest-fanout hubs when DAG consumer counts are available.
    if let Some(fmap) = fanout {
        let mut by_fanout: Vec<(u32, u64)> = valid
            .iter()
            .filter_map(|&v| fmap.get(&v).copied().filter(|&c| c > 0).map(|c| (c, v)))
            .collect();
        by_fanout.sort_unstable_by(|lhs, rhs| rhs.cmp(lhs));
        for (_, hub) in by_fanout.into_iter().take(anchor_k) {
            push_unique(&mut out, &mut selected, hub);
        }
    }

    // Populate bit-buckets and pick best representative per evenly spaced populated bucket.
    let mut buckets: [Vec<u64>; 64] = core::array::from_fn(|_| Vec::new());
    for &val in &valid {
        let b = (64 - val.leading_zeros()).min(63) as usize;
        buckets[b].push(val);
    }
    let fanout_score = |v: u64| -> (u32, u64) {
        let deg = fanout.and_then(|m| m.get(&v).copied()).unwrap_or(0);
        (deg, v)
    };
    for bucket in &mut buckets {
        bucket.sort_unstable_by_key(|&v| std::cmp::Reverse(fanout_score(v)));
    }
    let populated: Vec<usize> = (0..64).filter(|&b| !buckets[b].is_empty()).collect();

    if !populated.is_empty() && out.len() < max_len {
        let rem = max_len - out.len();
        if populated.len() <= rem {
            for &b in &populated {
                if let Some(&cand) = buckets[b].iter().find(|&&v| !selected.contains(&v)) {
                    push_unique(&mut out, &mut selected, cand);
                }
            }
        } else {
            for i in 0..rem {
                let b = populated[(i * populated.len()) / rem];
                if let Some(&cand) = buckets[b].iter().find(|&&v| !selected.contains(&v)) {
                    push_unique(&mut out, &mut selected, cand);
                }
            }
        }
    }

    // Round-robin backfill across populated buckets (largest-to-smallest, then remaining).
    if out.len() < max_len {
        let mut cursor = [0usize; 64];
        let mut progressed = true;
        while out.len() < max_len && progressed {
            progressed = false;
            for &b in populated.iter().rev() {
                while cursor[b] < buckets[b].len() {
                    let cand = buckets[b][cursor[b]];
                    cursor[b] += 1;
                    if push_unique(&mut out, &mut selected, cand) {
                        progressed = true;
                        break;
                    }
                }
                if out.len() >= max_len {
                    break;
                }
            }
        }
    }

    out.sort_unstable();
    out.dedup();
    out
}

/// Selects up to `max_len` scale-diverse representatives evenly stratified across all populated
/// bit-buckets while preserving `1` and largest anchors.
#[must_use]
pub fn compact_entropy_pool(pool: &[u64], value_limit: u64, max_len: usize) -> Vec<u64> {
    compact_entropy_pool_weighted(pool, value_limit, max_len, &[], None)
}
