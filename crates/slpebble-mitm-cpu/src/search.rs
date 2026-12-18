//! Bidirectional MITM (Primitives A, B, D), affine scanner trait, and parallel batch synthesis.

use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;
use slpebble_core::{Op, checked_apply};
use slpebble_num::{
    convergents, enumerate_divisors_into, factor_into, icbrt_u64, is_prime_u64, isqrt_u64,
};
use smallvec::SmallVec;

use crate::frontier::{b1_single, build_frontiers};
use crate::scratch::{FrontierScratch, TargetScratch, U64BuildHasher, ValLoc};

/// Single arithmetic step inside a synthesized straight-line path.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PathStep {
    /// Operator applied.
    pub op: Op,
    /// Left operand value.
    pub left: u64,
    /// Right operand value.
    pub right: u64,
    /// Verified output value.
    pub out: u64,
}

/// Verified sequence of arithmetic steps computing `target` from a pool `P`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthesizedPath {
    /// Final value synthesized by this path.
    pub target: u64,
    /// Ordered arithmetic steps (empty when `target` is already in `P`).
    pub steps: SmallVec<[PathStep; 8]>,
}

impl SynthesizedPath {
    /// Number of arithmetic instructions in this path.
    #[inline]
    #[must_use]
    pub fn cost(&self) -> usize {
        self.steps.len()
    }
}

/// Shared depth-1 or depth-2 intermediate candidate ranked across multiple targets.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeVote {
    /// Intermediate value in `F1 U F2` not present in `P` or `targets`.
    pub value: u64,
    /// Minimal 1- or 2-step derivation of `value` from `P`.
    pub steps: SmallVec<[PathStep; 2]>,
    /// Depth cost (`1` or `2`) of materializing `value`.
    pub step_cost: u8,
    /// Indices into `targets` whose cost decreases when `value` is added to `P`.
    pub helped_targets: SmallVec<[u16; 8]>,
    /// Gross instruction savings summed across helped targets.
    pub total_saved_ops: u32,
    /// Net global instruction savings (`total_saved_ops - step_cost`).
    pub net_savings: i32,
    /// Tie-broken ranking score (`net_savings + scale_novelty_bonus`).
    pub score: f64,
}

/// Result of synthesizing a batch of targets against a common pool `P`.
#[derive(Clone, Debug, Default)]
pub struct BatchSynthesisResult {
    /// Best verified path found for each target index (or `None`).
    pub paths: Vec<Option<SynthesizedPath>>,
    /// Top ranked multi-target bridges discovered by Primitive D.
    pub bridges: Vec<BridgeVote>,
}

/// Search depth, factorization, and bridge harvesting configuration.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MitmConfig {
    /// Maximum target synthesis depth attempted.
    pub max_depth: u8,
    /// Enable exhaustive depth-4 topology search beyond fast `B1(B1(t, P))` hits.
    pub exact_depth4: bool,
    /// Enable Primitive B factorization of `t` and `B1(t, P)`.
    pub enable_factorization: bool,
    /// Divisor enumeration cap per integer factored.
    pub max_divisors: usize,
    /// Maximum number of `B1(t, P)` pre-images factored in Primitive B.
    pub max_b1_factorizations: usize,
    /// Enable Primitive D multi-target bridge extraction.
    pub enable_bridges: bool,
    /// Maximum number of ranked bridges returned per batch.
    pub max_bridges: usize,
    /// Number of alternative paths retained per target for bridge voting.
    pub keep_alt_paths: usize,
    /// Enable extended depth `5..=7` topologies (nearest-product `F2`, `F2 +- F2`, near-powers,
    /// continued-fraction convergents, and sieved `t +- c` shifts).
    pub enable_extra_topologies: bool,
}

impl MitmConfig {
    /// Low-latency configuration suited for LNS cut repair and frequent inner loops.
    #[must_use]
    pub const fn fast_repair() -> Self {
        Self {
            max_depth: 6,
            exact_depth4: false,
            enable_factorization: true,
            max_divisors: 2_048,
            max_b1_factorizations: 16,
            enable_bridges: false,
            max_bridges: 0,
            keep_alt_paths: 1,
            enable_extra_topologies: false,
        }
    }

    /// Deep exhaustive CPU configuration enabling exact depth-4 search, extra depth 5-7
    /// topologies, and Primitive D bridges.
    #[must_use]
    pub const fn deep_cpu() -> Self {
        Self {
            max_depth: 7,
            exact_depth4: true,
            enable_factorization: true,
            max_divisors: 2_048,
            max_b1_factorizations: 256,
            enable_bridges: true,
            max_bridges: 64,
            keep_alt_paths: 4,
            enable_extra_topologies: true,
        }
    }
}

/// Optional remainder filter pushed into [`AffineScanner::scan_affine_filtered`].
#[derive(Clone, Debug, Default)]
pub struct AffineFilter<'a> {
    /// When set, reject nonzero remainders `w_val` exceeding this bit length (`64 - leading_zeros`).
    pub max_w_bits: Option<u8>,
    /// When set, allow only `exact_div` hits (`w_val == 0`) or remainders present in this slice.
    pub w_allowed: Option<&'a [u64]>,
}

impl AffineFilter<'_> {
    /// Returns `true` when `(w_val, exact_div)` satisfies both bit-width and membership filters.
    #[inline]
    #[must_use]
    pub fn allows(&self, w_val: u64, exact_div: bool) -> bool {
        if exact_div || w_val == 0 {
            return true;
        }
        if let Some(max_bits) = self.max_w_bits {
            let bits = 64 - w_val.leading_zeros();
            if bits > u32::from(max_bits) {
                return false;
            }
        }
        if let Some(allowed) = self.w_allowed
            && !allowed.contains(&w_val)
        {
            return false;
        }
        true
    }
}

/// Verified affine-product hit `t = u * v +- w` discovered by an `AffineScanner`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineHit {
    /// Index of the matched target inside the batch slice.
    pub target_idx: u16,
    /// Multiplier operand `u`.
    pub u_val: u64,
    /// Quotient or ceiling factor `v` inside `F2(P)`.
    pub v_val: u64,
    /// Remainder or complement term `w` (`0` when `exact_div` is `true`).
    pub w_val: u64,
    /// `true` for additive remainder `u * v + w`, `false` for subtractive `u * v - w`.
    pub add_w: bool,
    /// `true` when `t = u * v` with zero remainder.
    pub exact_div: bool,
}

/// Hardware-agnostic affine-product scanner interface implemented by CPU and CUDA backends.
pub trait AffineScanner: Send + Sync {
    /// Scans `t = u * v +- w` hits where `v in f2_values` and every operand stays within `value_limit`.
    fn scan_affine(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
    ) -> Vec<AffineHit>;

    /// Scans affine hits matching `filter`, truncating only after filtering.
    fn scan_affine_filtered(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
        filter: &AffineFilter<'_>,
    ) -> Vec<AffineHit> {
        let fetch_cap = max_hits.saturating_mul(32).clamp(1_024, 65_536);
        let mut hits = self.scan_affine(u_candidates, f2_values, targets, value_limit, fetch_cap);
        hits.retain(|hit| filter.allows(hit.w_val, hit.exact_div));
        hits.truncate(max_hits);
        hits
    }
}

type B1Cand = (u64, PathStep, Option<u64>);

struct PathCollector {
    keep_cap: usize,
    max_depth: usize,
    max_alts_enabled: bool,
    alts: Vec<SynthesizedPath>,
    best_cost: usize,
}

impl PathCollector {
    fn new(keep_cap: usize, max_depth: u8) -> Self {
        let cap = keep_cap.max(1);
        Self {
            keep_cap: cap,
            max_depth: usize::from(max_depth),
            max_alts_enabled: cap > 1,
            alts: Vec::with_capacity(cap),
            best_cost: usize::MAX,
        }
    }

    #[inline]
    fn best_cost(&self) -> usize {
        self.best_cost
    }

    #[inline]
    fn accept_with_prereqs(
        &mut self,
        scratch: &FrontierScratch,
        target: u64,
        prereq_vals: &[u64],
        tail_steps: &[PathStep],
    ) {
        let Some(path) = build_and_verify_path(scratch, target, prereq_vals, tail_steps) else {
            return;
        };
        let cost = path.cost();
        if cost > self.max_depth {
            return;
        }
        if cost < self.best_cost {
            self.best_cost = cost;
        }
        if !self.max_alts_enabled {
            if self.alts.is_empty() || cost < self.alts[0].cost() {
                self.alts.clear();
                self.alts.push(path);
            }
            return;
        }
        if self
            .alts
            .iter()
            .any(|existing| existing.steps == path.steps)
        {
            return;
        }
        self.alts.push(path);
        self.alts.sort_by_key(SynthesizedPath::cost);
        if self.alts.len() > self.keep_cap {
            self.alts.truncate(self.keep_cap);
        }
    }

    fn take_best(self) -> Option<SynthesizedPath> {
        self.alts.into_iter().min_by_key(SynthesizedPath::cost)
    }
}

#[inline]
fn value_is_present(scratch: &FrontierScratch, steps: &[PathStep], val: u64) -> bool {
    scratch.is_in_pool(val) || steps.iter().any(|step| step.out == val)
}

fn materialize_from_scratch(
    scratch: &FrontierScratch,
    val: u64,
    steps: &mut SmallVec<[PathStep; 8]>,
) -> bool {
    if value_is_present(scratch, steps, val) {
        return true;
    }
    match scratch.lookup(val) {
        Some(ValLoc::Pool(_)) => true,
        Some(ValLoc::F1(idx)) => {
            let entry = &scratch.f1[idx as usize];
            if !scratch.is_in_pool(entry.left_val) || !scratch.is_in_pool(entry.right_val) {
                return false;
            }
            if checked_apply(
                entry.op,
                entry.left_val,
                entry.right_val,
                scratch.value_limit,
            ) != Some(entry.val)
            {
                return false;
            }
            steps.push(PathStep {
                op: entry.op,
                left: entry.left_val,
                right: entry.right_val,
                out: entry.val,
            });
            true
        }
        Some(ValLoc::F2(idx)) => {
            let entry = &scratch.f2[idx as usize];
            let parent = &scratch.f1[entry.parent_f1_idx as usize];
            if !materialize_from_scratch(scratch, parent.val, steps) {
                return false;
            }
            let (left, right) = if entry.self_op {
                (parent.val, parent.val)
            } else if entry.parent_is_left {
                (parent.val, entry.other_val)
            } else {
                (entry.other_val, parent.val)
            };
            if !value_is_present(scratch, steps, left) || !value_is_present(scratch, steps, right) {
                return false;
            }
            if value_is_present(scratch, steps, entry.val) {
                return true;
            }
            if checked_apply(entry.op, left, right, scratch.value_limit) != Some(entry.val) {
                return false;
            }
            steps.push(PathStep {
                op: entry.op,
                left,
                right,
                out: entry.val,
            });
            true
        }
        None => false,
    }
}

fn verify_and_prune_steps(
    scratch: &FrontierScratch,
    target: u64,
    steps: &[PathStep],
) -> Option<SynthesizedPath> {
    if scratch.is_in_pool(target) {
        return Some(SynthesizedPath {
            target,
            steps: SmallVec::new(),
        });
    }
    if steps.is_empty() || steps.len() > 16 {
        return None;
    }

    // Verify full forward semantics from pool first.
    let mut produced: SmallVec<[u64; 16]> = SmallVec::new();
    for step in steps {
        let left_ok = scratch.is_in_pool(step.left) || produced.contains(&step.left);
        let right_ok = scratch.is_in_pool(step.right) || produced.contains(&step.right);
        if !left_ok || !right_ok {
            return None;
        }
        if checked_apply(step.op, step.left, step.right, scratch.value_limit) != Some(step.out) {
            return None;
        }
        produced.push(step.out);
    }

    let target_step_idx = steps.iter().rposition(|step| step.out == target)?;
    let mut needed = [false; 16];
    needed[target_step_idx] = true;
    for idx in (0..=target_step_idx).rev() {
        if !needed[idx] {
            continue;
        }
        let step = &steps[idx];
        for operand in [step.left, step.right] {
            if !scratch.is_in_pool(operand)
                && let Some(prod_idx) = steps[..idx].iter().position(|prev| prev.out == operand)
            {
                needed[prod_idx] = true;
            }
        }
    }

    let mut clean: SmallVec<[PathStep; 8]> = SmallVec::new();
    for (idx, step) in steps[..=target_step_idx].iter().enumerate() {
        if needed[idx] && !value_is_present(scratch, &clean, step.out) {
            clean.push(*step);
        }
    }
    if clean.last().is_some_and(|last| last.out == target) {
        Some(SynthesizedPath {
            target,
            steps: clean,
        })
    } else {
        None
    }
}

fn build_and_verify_path(
    scratch: &FrontierScratch,
    target: u64,
    prereq_vals: &[u64],
    tail_steps: &[PathStep],
) -> Option<SynthesizedPath> {
    if target == 0 || target > scratch.value_limit {
        return None;
    }
    if scratch.is_in_pool(target) {
        return Some(SynthesizedPath {
            target,
            steps: SmallVec::new(),
        });
    }

    let mut raw: SmallVec<[PathStep; 8]> = SmallVec::new();
    for &pval in prereq_vals {
        if !materialize_from_scratch(scratch, pval, &mut raw) {
            return None;
        }
    }
    for &step in tail_steps {
        if value_is_present(scratch, &raw, step.out) {
            continue;
        }
        if !value_is_present(scratch, &raw, step.left)
            && !materialize_from_scratch(scratch, step.left, &mut raw)
        {
            return None;
        }
        if !value_is_present(scratch, &raw, step.right)
            && !materialize_from_scratch(scratch, step.right, &mut raw)
        {
            return None;
        }
        if checked_apply(step.op, step.left, step.right, scratch.value_limit) != Some(step.out) {
            return None;
        }
        raw.push(step);
    }

    verify_and_prune_steps(scratch, target, &raw)
}

#[inline]
fn step_from_u_and_x(u_val: u64, x_val: u64, op: Op, u_is_left: bool, goal: u64) -> PathStep {
    if u_is_left {
        PathStep {
            op,
            left: u_val,
            right: x_val,
            out: goal,
        }
    } else {
        PathStep {
            op,
            left: x_val,
            right: u_val,
            out: goal,
        }
    }
}

/// Checks whether `goal` can be produced in 1 step from `base` and either `base` itself or `F0`.
#[must_use]
fn one_step_from(scratch: &FrontierScratch, base: u64, goal: u64) -> Option<PathStep> {
    let limit = scratch.value_limit;
    if base == 0 || goal == 0 || base > limit || goal > limit || base == goal {
        return None;
    }
    if base <= limit - base && base + base == goal {
        return Some(PathStep {
            op: Op::Add,
            left: base,
            right: base,
            out: goal,
        });
    }
    if base > 1 && base <= limit / base && base * base == goal {
        return Some(PathStep {
            op: Op::Mul,
            left: base,
            right: base,
            out: goal,
        });
    }
    for (p_val, op, p_is_left) in b1_single(goal, base, limit) {
        if scratch.is_in_pool(p_val) {
            return Some(step_from_u_and_x(p_val, base, op, p_is_left, goal));
        }
    }
    None
}

/// Checks whether `goal` equals `a op b` or `b op a` within `value_limit`.
#[inline]
fn one_step_pair(val_a: u64, val_b: u64, goal: u64, value_limit: u64) -> Option<PathStep> {
    if goal == 0 || goal > value_limit {
        return None;
    }
    for op in [Op::Add, Op::Mul, Op::Sub, Op::Div] {
        if checked_apply(op, val_a, val_b, value_limit) == Some(goal) {
            return Some(PathStep {
                op,
                left: val_a,
                right: val_b,
                out: goal,
            });
        }
        if !op.is_commutative() && checked_apply(op, val_b, val_a, value_limit) == Some(goal) {
            return Some(PathStep {
                op,
                left: val_b,
                right: val_a,
                out: goal,
            });
        }
    }
    None
}

/// Runs Primitive A up to depth 3 on `goal`, writing into `collector` (optionally also recording depth-4 `4B` hits).
fn search_depth_le3(
    scratch: &FrontierScratch,
    goal: u64,
    need_exact_cost_target: bool,
    collector: &mut PathCollector,
) {
    let limit = scratch.value_limit;
    if goal == 0 || goal > limit {
        return;
    }

    if scratch.lookup(goal).is_some() {
        collector.accept_with_prereqs(scratch, goal, &[goal], &[]);
        if !need_exact_cost_target || collector.best_cost() <= 1 {
            return;
        }
    }

    // 3A: goal = u op p with u in B1(goal, P) intersect F2.
    for &p_val in &scratch.sorted_pool {
        for (u_val, op, u_is_left) in b1_single(goal, p_val, limit) {
            if let Some(loc) = scratch.lookup(u_val) {
                let tail = [step_from_u_and_x(u_val, p_val, op, u_is_left, goal)];
                collector.accept_with_prereqs(scratch, goal, &[u_val], &tail);
                if loc.depth() <= 1 && !need_exact_cost_target {
                    return;
                }
            }
        }
    }

    // 3B: goal = u + u or u * u with u in F2.
    if goal.is_multiple_of(2) {
        let half = goal / 2;
        if scratch.lookup(half).is_some() {
            let tail = [PathStep {
                op: Op::Add,
                left: half,
                right: half,
                out: goal,
            }];
            collector.accept_with_prereqs(scratch, goal, &[half], &tail);
        }
    }
    let root = isqrt_u64(goal);
    if root > 1 && root * root == goal && scratch.lookup(root).is_some() {
        let tail = [PathStep {
            op: Op::Mul,
            left: root,
            right: root,
            out: goal,
        }];
        collector.accept_with_prereqs(scratch, goal, &[root], &tail);
    }

    if !need_exact_cost_target && collector.best_cost() <= 3 {
        return;
    }

    // 3C & balanced F1 op F1 (plus opportunistic 4B when y is in F2 from a different F1 parent).
    for (f1_idx, f1_entry) in scratch.f1.iter().enumerate() {
        let x_val = f1_entry.val;
        for (y_val, op, y_is_left) in b1_single(goal, x_val, limit) {
            let final_step = step_from_u_and_x(y_val, x_val, op, y_is_left, goal);
            match scratch.lookup(y_val) {
                Some(ValLoc::Pool(_) | ValLoc::F1(_)) => {
                    collector.accept_with_prereqs(scratch, goal, &[x_val, y_val], &[final_step]);
                }
                Some(ValLoc::F2(f2_idx)) => {
                    let parent_idx = scratch.f2[f2_idx as usize].parent_f1_idx as usize;
                    if parent_idx == f1_idx {
                        collector.accept_with_prereqs(
                            scratch,
                            goal,
                            &[y_val, x_val],
                            &[final_step],
                        );
                    } else if let Some(shared_step) = one_step_from(scratch, x_val, y_val) {
                        collector.accept_with_prereqs(
                            scratch,
                            goal,
                            &[x_val],
                            &[shared_step, final_step],
                        );
                    } else {
                        // Disjoint F1 parent + F2 gives valid 4-op 4B path.
                        collector.accept_with_prereqs(
                            scratch,
                            goal,
                            &[x_val, y_val],
                            &[final_step],
                        );
                    }
                }
                None => {}
            }
        }
    }
}

fn search_depth4_fast(scratch: &FrontierScratch, target: u64, collector: &mut PathCollector) {
    let limit = scratch.value_limit;
    for &p_val in &scratch.sorted_pool {
        for (u_val, op, u_is_left) in b1_single(target, p_val, limit) {
            let tail_to_target = step_from_u_and_x(u_val, p_val, op, u_is_left, target);
            // Fast 4A: u in B1(target, P) and B1(u, P) intersects F2.
            for &q_val in &scratch.sorted_pool {
                for (w_val, op_w, w_is_left) in b1_single(u_val, q_val, limit) {
                    if scratch.lookup(w_val).is_some() {
                        let step_u = step_from_u_and_x(w_val, q_val, op_w, w_is_left, u_val);
                        collector.accept_with_prereqs(
                            scratch,
                            target,
                            &[w_val],
                            &[step_u, tail_to_target],
                        );
                    }
                }
            }
            if u_val.is_multiple_of(2) {
                let half = u_val / 2;
                if scratch.lookup(half).is_some() {
                    let step_u = PathStep {
                        op: Op::Add,
                        left: half,
                        right: half,
                        out: u_val,
                    };
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[half],
                        &[step_u, tail_to_target],
                    );
                }
            }
            let root = isqrt_u64(u_val);
            if root > 1 && root * root == u_val && scratch.lookup(root).is_some() {
                let step_u = PathStep {
                    op: Op::Mul,
                    left: root,
                    right: root,
                    out: u_val,
                };
                collector.accept_with_prereqs(scratch, target, &[root], &[step_u, tail_to_target]);
            }
        }
    }
}

fn search_depth4_exact(
    scratch: &FrontierScratch,
    target: u64,
    need_alts: bool,
    collector: &mut PathCollector,
) {
    let limit = scratch.value_limit;
    let mut sub_collector = PathCollector::new(1, 3);

    // Case 1: t = v3 op p with p in P and v3 synthesized in <= 3 ops.
    for &p_val in &scratch.sorted_pool {
        for (v3_val, op, v3_is_left) in b1_single(target, p_val, limit) {
            sub_collector.alts.clear();
            sub_collector.best_cost = usize::MAX;
            search_depth_le3(scratch, v3_val, false, &mut sub_collector);
            if let Some(sub_path) = sub_collector.alts.first()
                && sub_path.cost() <= 3
            {
                let mut combined = sub_path.steps.clone();
                combined.push(step_from_u_and_x(v3_val, p_val, op, v3_is_left, target));
                collector.accept_with_prereqs(scratch, target, &[], &combined);
                if !need_alts && collector.best_cost() <= 4 {
                    return;
                }
            }
        }
    }

    // Case 2: t = v3 + v3 or t = v3 * v3 with v3 synthesized in <= 3 ops.
    if target.is_multiple_of(2) {
        let half = target / 2;
        sub_collector.alts.clear();
        sub_collector.best_cost = usize::MAX;
        search_depth_le3(scratch, half, false, &mut sub_collector);
        if let Some(sub_path) = sub_collector.alts.first()
            && sub_path.cost() <= 3
        {
            let mut combined = sub_path.steps.clone();
            combined.push(PathStep {
                op: Op::Add,
                left: half,
                right: half,
                out: target,
            });
            collector.accept_with_prereqs(scratch, target, &[], &combined);
            if !need_alts && collector.best_cost() <= 4 {
                return;
            }
        }
    }
    let root = isqrt_u64(target);
    if root > 1 && root * root == target {
        sub_collector.alts.clear();
        sub_collector.best_cost = usize::MAX;
        search_depth_le3(scratch, root, false, &mut sub_collector);
        if let Some(sub_path) = sub_collector.alts.first()
            && sub_path.cost() <= 3
        {
            let mut combined = sub_path.steps.clone();
            combined.push(PathStep {
                op: Op::Mul,
                left: root,
                right: root,
                out: target,
            });
            collector.accept_with_prereqs(scratch, target, &[], &combined);
            if !need_alts && collector.best_cost() <= 4 {
                return;
            }
        }
    }

    // Case 3: t = v3 op v1 with v1 in F1 and v3 computed in 2 additional ops using {v1} U P.
    for f1_entry in &scratch.f1 {
        let v1_val = f1_entry.val;
        for (v3_val, op_final, v3_is_left) in b1_single(target, v1_val, limit) {
            let final_step = step_from_u_and_x(v3_val, v1_val, op_final, v3_is_left, target);
            // v3 = v2 + v2 or v3 = v2 * v2
            if v3_val.is_multiple_of(2) {
                let v2_val = v3_val / 2;
                let step_v3 = PathStep {
                    op: Op::Add,
                    left: v2_val,
                    right: v2_val,
                    out: v3_val,
                };
                if matches!(scratch.lookup(v2_val), Some(ValLoc::F1(_))) {
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[v1_val, v2_val],
                        &[step_v3, final_step],
                    );
                } else if let Some(step_v2) = one_step_from(scratch, v1_val, v2_val) {
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[v1_val],
                        &[step_v2, step_v3, final_step],
                    );
                }
            }
            let v3_root = isqrt_u64(v3_val);
            if v3_root > 1 && v3_root * v3_root == v3_val {
                let step_v3 = PathStep {
                    op: Op::Mul,
                    left: v3_root,
                    right: v3_root,
                    out: v3_val,
                };
                if matches!(scratch.lookup(v3_root), Some(ValLoc::F1(_))) {
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[v1_val, v3_root],
                        &[step_v3, final_step],
                    );
                } else if let Some(step_v2) = one_step_from(scratch, v1_val, v3_root) {
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[v1_val],
                        &[step_v2, step_v3, final_step],
                    );
                }
            }
            // v3 = v2 op v1
            for (v2_val, op_mid, v2_is_left) in b1_single(v3_val, v1_val, limit) {
                let step_v3 = step_from_u_and_x(v2_val, v1_val, op_mid, v2_is_left, v3_val);
                if matches!(scratch.lookup(v2_val), Some(ValLoc::F1(_))) {
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[v1_val, v2_val],
                        &[step_v3, final_step],
                    );
                } else if let Some(step_v2) = one_step_from(scratch, v1_val, v2_val) {
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[v1_val],
                        &[step_v2, step_v3, final_step],
                    );
                }
            }
            // v3 = v2 op p with p in P
            for &p_val in &scratch.sorted_pool {
                for (v2_val, op_mid, v2_is_left) in b1_single(v3_val, p_val, limit) {
                    let step_v3 = step_from_u_and_x(v2_val, p_val, op_mid, v2_is_left, v3_val);
                    if let Some(step_v2) = one_step_from(scratch, v1_val, v2_val) {
                        collector.accept_with_prereqs(
                            scratch,
                            target,
                            &[v1_val],
                            &[step_v2, step_v3, final_step],
                        );
                    }
                }
            }
            if !need_alts && collector.best_cost() <= 4 {
                return;
            }
        }
    }

    // Case 4: t = v3 op v2 (4C diamond / shared-parent chains).
    if scratch.f1.len().saturating_mul(scratch.sorted_pool.len()) <= 50_000 {
        // Exhaustive mode for small pools so duplicate F2 collisions never hide a raw pair.
        for f1_entry in &scratch.f1 {
            let v1_val = f1_entry.val;
            let f1_step = PathStep {
                op: f1_entry.op,
                left: f1_entry.left_val,
                right: f1_entry.right_val,
                out: v1_val,
            };
            // Self-ops producing v2 from v1.
            let mut v2_cands: SmallVec<[PathStep; 64]> = SmallVec::new();
            if v1_val <= limit - v1_val {
                v2_cands.push(PathStep {
                    op: Op::Add,
                    left: v1_val,
                    right: v1_val,
                    out: v1_val + v1_val,
                });
            }
            if v1_val > 1 && v1_val <= limit / v1_val {
                v2_cands.push(PathStep {
                    op: Op::Mul,
                    left: v1_val,
                    right: v1_val,
                    out: v1_val * v1_val,
                });
            }
            for &p_val in &scratch.sorted_pool {
                for op in [Op::Add, Op::Mul, Op::Sub, Op::Div] {
                    if let Some(out) = checked_apply(op, v1_val, p_val, limit) {
                        v2_cands.push(PathStep {
                            op,
                            left: v1_val,
                            right: p_val,
                            out,
                        });
                    }
                    if !op.is_commutative()
                        && let Some(out) = checked_apply(op, p_val, v1_val, limit)
                    {
                        v2_cands.push(PathStep {
                            op,
                            left: p_val,
                            right: v1_val,
                            out,
                        });
                    }
                }
            }
            for v2_step in v2_cands {
                let v2_val = v2_step.out;
                for (v3_val, op_final, v3_is_left) in b1_single(target, v2_val, limit) {
                    let final_step =
                        step_from_u_and_x(v3_val, v2_val, op_final, v3_is_left, target);
                    let v3_step = one_step_from(scratch, v1_val, v3_val)
                        .or_else(|| one_step_from(scratch, v2_val, v3_val))
                        .or_else(|| one_step_pair(v1_val, v2_val, v3_val, limit));
                    if let Some(step_v3) = v3_step {
                        collector.accept_with_prereqs(
                            scratch,
                            target,
                            &[],
                            &[f1_step, v2_step, step_v3, final_step],
                        );
                    }
                }
            }
            if !need_alts && collector.best_cost() <= 4 {
                return;
            }
        }
    } else {
        for f2_entry in &scratch.f2 {
            let v1_val = scratch.f1[f2_entry.parent_f1_idx as usize].val;
            let v2_val = f2_entry.val;
            for (v3_val, op_final, v3_is_left) in b1_single(target, v2_val, limit) {
                let final_step = step_from_u_and_x(v3_val, v2_val, op_final, v3_is_left, target);
                let v3_step = one_step_from(scratch, v1_val, v3_val)
                    .or_else(|| one_step_from(scratch, v2_val, v3_val))
                    .or_else(|| one_step_pair(v1_val, v2_val, v3_val, limit));
                if let Some(step_v3) = v3_step {
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[v2_val],
                        &[step_v3, final_step],
                    );
                } else if let Some(ValLoc::F2(f2_idx3)) = scratch.lookup(v3_val) {
                    // Recover asymmetric F2 diamond collisions using v3's canonical F1 parent.
                    let v1_alt_idx = scratch.f2[f2_idx3 as usize].parent_f1_idx as usize;
                    let v1_alt = scratch.f1[v1_alt_idx].val;
                    let v2_step = one_step_from(scratch, v1_alt, v2_val)
                        .or_else(|| one_step_from(scratch, v3_val, v2_val))
                        .or_else(|| one_step_pair(v1_alt, v3_val, v2_val, limit));
                    if let Some(step_v2) = v2_step {
                        collector.accept_with_prereqs(
                            scratch,
                            target,
                            &[v3_val],
                            &[step_v2, final_step],
                        );
                    }
                }
            }
            if !need_alts && collector.best_cost() <= 4 {
                return;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_divisor_pair_paths(
    scratch: &FrontierScratch,
    target: u64,
    cand_val: u64,
    tail_steps: &[PathStep],
    tail_prereqs: &[u64],
    skip_prime_check: bool,
    config: &MitmConfig,
    tscratch: &mut TargetScratch,
    collector: &mut PathCollector,
) {
    if cand_val <= 3 || (!skip_prime_check && is_prime_u64(cand_val)) {
        return;
    }
    factor_into(
        cand_val,
        &mut tscratch.factors,
        &mut tscratch.factor_scratch,
    );
    let max_d = isqrt_u64(cand_val);
    enumerate_divisors_into(
        cand_val,
        &tscratch.factors,
        2,
        max_d,
        config.max_divisors,
        &mut tscratch.divisors,
    );
    for &div_d in &tscratch.divisors {
        let quot_q = cand_val / div_d;
        let loc_d = scratch.lookup(div_d);
        let loc_q = scratch.lookup(quot_q);
        let mul_step = PathStep {
            op: Op::Mul,
            left: div_d,
            right: quot_q,
            out: cand_val,
        };

        if loc_d.is_some() && loc_q.is_some() {
            let mut steps: SmallVec<[PathStep; 4]> = SmallVec::new();
            steps.push(mul_step);
            steps.extend_from_slice(tail_steps);
            let mut prereqs: SmallVec<[u64; 4]> = SmallVec::new();
            prereqs.push(div_d);
            prereqs.push(quot_q);
            prereqs.extend_from_slice(tail_prereqs);
            collector.accept_with_prereqs(scratch, target, &prereqs, &steps);
            continue;
        }

        if tail_steps.is_empty() && config.exact_depth4 && config.max_depth >= 6 {
            let (known_opt, missing) = match (loc_d, loc_q) {
                (Some(_), None) => (Some(div_d), quot_q),
                (None, Some(_)) => (Some(quot_q), div_d),
                _ => (None, 0),
            };
            if let Some(known) = known_opt {
                for &p_val in &scratch.sorted_pool {
                    for (u_val, op_u, u_is_left) in b1_single(missing, p_val, scratch.value_limit) {
                        if scratch.lookup(u_val).is_some() {
                            let step_missing =
                                step_from_u_and_x(u_val, p_val, op_u, u_is_left, missing);
                            collector.accept_with_prereqs(
                                scratch,
                                target,
                                &[known, u_val],
                                &[step_missing, mul_step],
                            );
                        }
                    }
                }
            }
        }
    }
}

fn search_primitive_b(
    scratch: &FrontierScratch,
    target: u64,
    config: &MitmConfig,
    tscratch: &mut TargetScratch,
    collector: &mut PathCollector,
) {
    try_divisor_pair_paths(
        scratch,
        target,
        target,
        &[],
        &[],
        false,
        config,
        tscratch,
        collector,
    );

    if config.max_b1_factorizations == 0 {
        return;
    }

    let limit = scratch.value_limit;
    let add_lim = limit.saturating_sub(target);
    let mul_lim = limit / target.max(1);
    let has_one = scratch.lookup(1).is_some();

    // 5 balanced buckets: 0=t/p, 1=add-diff(|t-p|), 2=t+-1, 3=t+p, 4=t*p or p/t.
    let mut buckets: [SmallVec<[B1Cand; 16]>; 5] = Default::default();
    if has_one {
        if target > 4 {
            let cand = target - 1;
            buckets[2].push((
                cand,
                PathStep {
                    op: Op::Add,
                    left: cand,
                    right: 1,
                    out: target,
                },
                Some(1),
            ));
        }
        if 1 <= add_lim {
            let cand = target + 1;
            buckets[2].push((
                cand,
                PathStep {
                    op: Op::Sub,
                    left: cand,
                    right: 1,
                    out: target,
                },
                Some(1),
            ));
        }
    }

    for &p_val in &scratch.sorted_pool {
        if p_val == 0 || p_val > limit {
            continue;
        }
        if p_val > 1 && target.is_multiple_of(p_val) {
            let cand = target / p_val;
            if cand > 3 {
                buckets[0].push((
                    cand,
                    PathStep {
                        op: Op::Mul,
                        left: cand,
                        right: p_val,
                        out: target,
                    },
                    None,
                ));
            }
        }
        if target > p_val && p_val != 1 {
            let cand = target - p_val;
            if cand > 3 {
                buckets[1].push((
                    cand,
                    PathStep {
                        op: Op::Add,
                        left: cand,
                        right: p_val,
                        out: target,
                    },
                    None,
                ));
            }
        } else if p_val > target {
            let cand = p_val - target;
            if cand > 3 {
                buckets[1].push((
                    cand,
                    PathStep {
                        op: Op::Sub,
                        left: p_val,
                        right: cand,
                        out: target,
                    },
                    None,
                ));
            }
        }
        if p_val > 1 && p_val <= add_lim {
            let cand = target + p_val;
            buckets[3].push((
                cand,
                PathStep {
                    op: Op::Sub,
                    left: cand,
                    right: p_val,
                    out: target,
                },
                None,
            ));
        }
        if p_val > 1 && p_val <= mul_lim {
            let cand = target * p_val;
            buckets[4].push((
                cand,
                PathStep {
                    op: Op::Div,
                    left: cand,
                    right: p_val,
                    out: target,
                },
                None,
            ));
        }
        if p_val > target && p_val.is_multiple_of(target) {
            let cand = p_val / target;
            if cand > 3 {
                buckets[4].push((
                    cand,
                    PathStep {
                        op: Op::Div,
                        left: p_val,
                        right: cand,
                        out: target,
                    },
                    None,
                ));
            }
        }
    }

    if !config.exact_depth4 {
        const QUICK_PRIMES: [u64; 6] = [2, 3, 5, 7, 11, 13];
        for bucket in &mut buckets[1..] {
            if bucket.len() > 1 {
                bucket.sort_unstable_by_key(|&(cand, _, _)| {
                    let mut cofac = cand;
                    for &sp in &QUICK_PRIMES {
                        while cofac.is_multiple_of(sp) {
                            cofac /= sp;
                        }
                    }
                    (cofac == cand && cand > 1_000_000_000_000, cofac)
                });
            }
        }
    }

    tscratch.b1_buf.clear();
    let mut seen_cands: Option<HashSet<u64, U64BuildHasher>> = (config.max_b1_factorizations > 32)
        .then(|| {
            HashSet::with_capacity_and_hasher(
                config.max_b1_factorizations * 2,
                U64BuildHasher::default(),
            )
        });
    let mut selected: SmallVec<[B1Cand; 32]> = SmallVec::new();
    let mut cursors = [0usize; 5];

    while selected.len() < config.max_b1_factorizations {
        let mut pushed_any = false;
        for b_idx in 0..5 {
            while cursors[b_idx] < buckets[b_idx].len() {
                let item = buckets[b_idx][cursors[b_idx]];
                cursors[b_idx] += 1;
                let fresh = match seen_cands {
                    Some(ref mut set) => set.insert(item.0),
                    None => !tscratch.b1_buf.contains(&item.0),
                };
                if fresh && item.0 > 3 && !is_prime_u64(item.0) {
                    tscratch.b1_buf.push(item.0);
                    selected.push(item);
                    pushed_any = true;
                    break;
                }
            }
            if selected.len() >= config.max_b1_factorizations {
                break;
            }
        }
        if !pushed_any {
            break;
        }
    }

    for (cand_val, tail_step, extra_prereq) in selected {
        let prereqs: SmallVec<[u64; 1]> = extra_prereq.into_iter().collect();
        try_divisor_pair_paths(
            scratch,
            target,
            cand_val,
            &[tail_step],
            &prereqs,
            true,
            config,
            tscratch,
            collector,
        );
    }
}

fn try_rem_step_from_x_p(
    scratch: &FrontierScratch,
    target: u64,
    rem: u64,
    is_add: bool,
    prereq_base: &[u64],
    mul_step: PathStep,
    collector: &mut PathCollector,
) {
    let limit = scratch.value_limit;
    let base_val = mul_step.out;
    let extra_x = mul_step.left;
    let extra_p = mul_step.right;
    let op_rem = if is_add { Op::Add } else { Op::Sub };
    if scratch.lookup(rem).is_some() {
        let final_step = PathStep {
            op: op_rem,
            left: base_val,
            right: rem,
            out: target,
        };
        let mut prereqs: SmallVec<[u64; 4]> = SmallVec::from_slice(prereq_base);
        prereqs.push(rem);
        collector.accept_with_prereqs(scratch, target, &prereqs, &[mul_step, final_step]);
        return;
    }
    if let Some(step_rem) = one_step_from(scratch, extra_x, rem)
        .or_else(|| one_step_from(scratch, extra_p, rem))
        .or_else(|| one_step_pair(extra_x, extra_p, rem, limit))
    {
        let final_step = PathStep {
            op: op_rem,
            left: base_val,
            right: rem,
            out: target,
        };
        collector.accept_with_prereqs(
            scratch,
            target,
            prereq_base,
            &[mul_step, step_rem, final_step],
        );
    }
}

fn search_extra_topologies(
    scratch: &FrontierScratch,
    target: u64,
    config: &MitmConfig,
    tscratch: &mut TargetScratch,
    collector: &mut PathCollector,
) {
    let limit = scratch.value_limit;
    if target == 0 || target > limit || config.max_depth < 5 {
        return;
    }
    let need_alts = config.keep_alt_paths > 1 || config.enable_bridges;

    // Topology 1: Sorted-F2 nearest-product splitting (t = X * p +- rem, p in F2).
    if !scratch.f2_sorted.is_empty() {
        let mut x_cands: SmallVec<[u64; 128]> = SmallVec::new();
        for &p in &scratch.sorted_pool {
            if p >= 2 {
                x_cands.push(p);
            }
        }
        let mut f1_sample: Vec<u64> = Vec::with_capacity(scratch.f1.len());
        for entry in &scratch.f1 {
            if entry.val >= 2 {
                f1_sample.push(entry.val);
            }
        }
        let top_start = if f1_sample.len() > 48 {
            let cut = f1_sample.len() - 48;
            f1_sample.select_nth_unstable(cut);
            cut
        } else {
            0
        };
        for &v in &f1_sample[top_start..] {
            if !x_cands.contains(&v) {
                x_cands.push(v);
            }
        }
        for x in x_cands {
            let q0 = target / x;
            let pos = scratch.f2_sorted.partition_point(|&v| v < q0);
            for offset in [-1isize, 0, 1] {
                let Some(idx) = pos.checked_add_signed(offset) else {
                    continue;
                };
                let Some(&p) = scratch.f2_sorted.get(idx) else {
                    continue;
                };
                let Some(prod) = checked_apply(Op::Mul, x, p, limit) else {
                    continue;
                };
                let mul_step = PathStep {
                    op: Op::Mul,
                    left: x,
                    right: p,
                    out: prod,
                };
                if prod == target {
                    collector.accept_with_prereqs(scratch, target, &[x, p], &[mul_step]);
                } else {
                    let is_add = target > prod;
                    let rem = target.abs_diff(prod);
                    try_rem_step_from_x_p(
                        scratch,
                        target,
                        rem,
                        is_add,
                        &[x, p],
                        mul_step,
                        collector,
                    );
                }
            }
        }
        if !need_alts && collector.best_cost() <= 5 {
            return;
        }
    }

    // Topology 2: O(|F2|) hash lookup for F2 +- F2.
    let mut f2_seen_hit = false;
    for entry in &scratch.f2 {
        let a = entry.val;
        if a < target {
            let b = target - a;
            if scratch.lookup(b).is_some() {
                let step = PathStep {
                    op: Op::Add,
                    left: a,
                    right: b,
                    out: target,
                };
                collector.accept_with_prereqs(scratch, target, &[a, b], &[step]);
                f2_seen_hit = true;
            }
        } else if a > target {
            let b = a - target;
            if scratch.lookup(b).is_some() {
                let step = PathStep {
                    op: Op::Sub,
                    left: a,
                    right: b,
                    out: target,
                };
                collector.accept_with_prereqs(scratch, target, &[a, b], &[step]);
                f2_seen_hit = true;
            }
        }
        if target <= limit - a {
            let b = a + target;
            if scratch.lookup(b).is_some() {
                let step = PathStep {
                    op: Op::Sub,
                    left: b,
                    right: a,
                    out: target,
                };
                collector.accept_with_prereqs(scratch, target, &[a, b], &[step]);
                f2_seen_hit = true;
            }
        }
        if f2_seen_hit && !need_alts && collector.best_cost() <= 5 {
            return;
        }
    }

    // Topology 3: Near-square and near-cube roots +- reachable delta.
    let r0 = isqrt_u64(target);
    for delta_r in -2i64..=2 {
        let Some(r) = r0.checked_add_signed(delta_r) else {
            continue;
        };
        if r >= 2
            && scratch.lookup(r).is_some()
            && let Some(sq) = checked_apply(Op::Mul, r, r, limit)
        {
            let sq_step = PathStep {
                op: Op::Mul,
                left: r,
                right: r,
                out: sq,
            };
            if sq == target {
                collector.accept_with_prereqs(scratch, target, &[r], &[sq_step]);
            } else {
                let rem = target.abs_diff(sq);
                let is_add = target > sq;
                let op_rem = if is_add { Op::Add } else { Op::Sub };
                if scratch.lookup(rem).is_some() {
                    let final_step = PathStep {
                        op: op_rem,
                        left: sq,
                        right: rem,
                        out: target,
                    };
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[r, rem],
                        &[sq_step, final_step],
                    );
                } else if let Some(step_rem) = one_step_from(scratch, r, rem) {
                    let final_step = PathStep {
                        op: op_rem,
                        left: sq,
                        right: rem,
                        out: target,
                    };
                    collector.accept_with_prereqs(
                        scratch,
                        target,
                        &[r],
                        &[sq_step, step_rem, final_step],
                    );
                }
            }
        }
    }

    if config.max_depth >= 6 {
        let c0 = icbrt_u64(target);
        for delta_c in -2i64..=2 {
            let Some(c) = c0.checked_add_signed(delta_c) else {
                continue;
            };
            if c >= 2
                && scratch.lookup(c).is_some()
                && let Some(sq) = checked_apply(Op::Mul, c, c, limit)
                && let Some(cube) = checked_apply(Op::Mul, sq, c, limit)
            {
                let sq_step = PathStep {
                    op: Op::Mul,
                    left: c,
                    right: c,
                    out: sq,
                };
                let cube_step = PathStep {
                    op: Op::Mul,
                    left: sq,
                    right: c,
                    out: cube,
                };
                if cube == target {
                    collector.accept_with_prereqs(scratch, target, &[c], &[sq_step, cube_step]);
                } else {
                    let rem = target.abs_diff(cube);
                    let is_add = target > cube;
                    let op_rem = if is_add { Op::Add } else { Op::Sub };
                    if scratch.lookup(rem).is_some() {
                        let final_step = PathStep {
                            op: op_rem,
                            left: cube,
                            right: rem,
                            out: target,
                        };
                        collector.accept_with_prereqs(
                            scratch,
                            target,
                            &[c, rem],
                            &[sq_step, cube_step, final_step],
                        );
                    }
                }
            }
        }
    }

    // Topology 4: Continued-fraction convergents of target / x.
    if config.max_depth >= 6 {
        let max_den = (limit / target).min(1_000_000);
        if max_den >= 2 {
            for &x in &scratch.sorted_pool {
                if x < 2 || x >= target {
                    continue;
                }
                for (p_conv, q_conv) in convergents(target, x, max_den) {
                    if q_conv < 2
                        || p_conv < 1
                        || scratch.lookup(p_conv).is_none()
                        || scratch.lookup(q_conv).is_none()
                    {
                        continue;
                    }
                    let Some(px) = checked_apply(Op::Mul, p_conv, x, limit) else {
                        continue;
                    };
                    let Some(qt) = checked_apply(Op::Mul, q_conv, target, limit) else {
                        continue;
                    };
                    let mul_step = PathStep {
                        op: Op::Mul,
                        left: p_conv,
                        right: x,
                        out: px,
                    };
                    let err = px.abs_diff(qt);
                    if err == 0 {
                        let div_step = PathStep {
                            op: Op::Div,
                            left: px,
                            right: q_conv,
                            out: target,
                        };
                        collector.accept_with_prereqs(
                            scratch,
                            target,
                            &[p_conv, x, q_conv],
                            &[mul_step, div_step],
                        );
                    } else if scratch.lookup(err).is_some() {
                        let adjust_op = if qt > px { Op::Add } else { Op::Sub };
                        if checked_apply(adjust_op, px, err, limit) == Some(qt) {
                            let adj_step = PathStep {
                                op: adjust_op,
                                left: px,
                                right: err,
                                out: qt,
                            };
                            let div_step = PathStep {
                                op: Op::Div,
                                left: qt,
                                right: q_conv,
                                out: target,
                            };
                            collector.accept_with_prereqs(
                                scratch,
                                target,
                                &[p_conv, x, err, q_conv],
                                &[mul_step, adj_step, div_step],
                            );
                        }
                    }
                }
            }
        }
    }

    // Topology 5: Trial-sieved t +- c factorization for small reachable shifts c.
    if config.enable_factorization && config.max_depth >= 6 {
        const SIEVE_PRIMES: [u64; 11] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31];
        let mut shifts: SmallVec<[u64; 64]> = SmallVec::new();
        for c in 1u64..=24 {
            if scratch.lookup(c).is_some() {
                shifts.push(c);
            }
        }
        for &p in scratch.sorted_pool.iter().take(16) {
            if p <= 4_096 && !shifts.contains(&p) {
                shifts.push(p);
            }
        }
        let mut sieved: SmallVec<[(u64, u64, Op, u64); 32]> = SmallVec::new();
        for c in shifts {
            for (cand_opt, op_back) in [
                (target.checked_sub(c).filter(|&v| v > 3), Op::Add),
                ((c <= limit - target).then_some(target + c), Op::Sub),
            ] {
                let Some(cand) = cand_opt else {
                    continue;
                };
                let mut cofac = cand;
                for &sp in &SIEVE_PRIMES {
                    while cofac.is_multiple_of(sp) {
                        cofac /= sp;
                    }
                }
                if cofac <= cand / 10 {
                    sieved.push((cofac, cand, op_back, c));
                }
            }
        }
        sieved.sort_unstable_by_key(|&(cofac, _, _, _)| cofac);
        for &(_, shifted, op_back, c) in sieved.iter().take(6) {
            if !is_prime_u64(shifted) {
                let tail = PathStep {
                    op: op_back,
                    left: shifted,
                    right: c,
                    out: target,
                };
                try_divisor_pair_paths(
                    scratch,
                    target,
                    shifted,
                    &[tail],
                    &[c],
                    true,
                    config,
                    tscratch,
                    collector,
                );
            }
        }
    }
}

fn search_target_internal(
    scratch: &FrontierScratch,
    target: u64,
    config: &MitmConfig,
    tscratch: &mut TargetScratch,
) -> PathCollector {
    let need_alts = config.keep_alt_paths > 1 || config.enable_bridges;
    let mut collector = PathCollector::new(config.keep_alt_paths, config.max_depth);
    if target == 0 || target > scratch.value_limit {
        return collector;
    }

    if let Some(loc) = scratch.lookup(target) {
        collector.accept_with_prereqs(scratch, target, &[target], &[]);
        if loc.depth() <= 1 || (!need_alts && loc.depth() <= 2) {
            return collector;
        }
    }

    if config.max_depth >= 3 {
        search_depth_le3(scratch, target, need_alts, &mut collector);
        if !need_alts && collector.best_cost() <= 3 {
            return collector;
        }
    }

    if config.max_depth >= 4 && (collector.best_cost() > 4 || need_alts) {
        if !config.exact_depth4 || !need_alts {
            search_depth4_fast(scratch, target, &mut collector);
        }
        if config.exact_depth4 && (collector.best_cost() > 4 || need_alts) {
            search_depth4_exact(scratch, target, need_alts, &mut collector);
        }
        if !need_alts && collector.best_cost() <= 4 {
            return collector;
        }
    }

    if config.enable_factorization
        && config.max_depth >= 3
        && (collector.best_cost() > 2 || need_alts)
    {
        search_primitive_b(scratch, target, config, tscratch, &mut collector);
    }

    if config.enable_extra_topologies
        && config.max_depth >= 5
        && (collector.best_cost() > 5 || need_alts)
    {
        search_extra_topologies(scratch, target, config, tscratch, &mut collector);
    }

    collector
}

/// Searches for the shortest legal DAG path from `scratch`'s pool to `target`.
pub fn search_target(
    scratch: &FrontierScratch,
    target: u64,
    config: &MitmConfig,
    tscratch: &mut TargetScratch,
) -> Option<SynthesizedPath> {
    search_target_internal(scratch, target, config, tscratch).take_best()
}

fn exact_cost_with_bridge(
    scratch: &FrontierScratch,
    path: &SynthesizedPath,
    bridge_val: u64,
) -> Option<usize> {
    if !path.steps.iter().any(|step| step.out == bridge_val) {
        return None;
    }
    if path.steps.len() > 16 {
        return None;
    }
    let mut needed = [false; 16];
    let last_idx = path.steps.len().checked_sub(1)?;
    needed[last_idx] = true;
    for idx in (0..=last_idx).rev() {
        if !needed[idx] {
            continue;
        }
        let step = &path.steps[idx];
        for operand in [step.left, step.right] {
            if operand != bridge_val
                && !scratch.is_in_pool(operand)
                && let Some(prod_idx) = path.steps[..idx]
                    .iter()
                    .position(|prev| prev.out == operand)
            {
                needed[prod_idx] = true;
            }
        }
    }
    let count = needed[..=last_idx].iter().filter(|&&flag| flag).count();
    Some(count)
}

fn harvest_bridges(
    scratch: &FrontierScratch,
    targets: &[u64],
    collectors: &[PathCollector],
    config: &MitmConfig,
) -> Vec<BridgeVote> {
    if !config.enable_bridges || config.max_bridges == 0 || targets.len() < 2 {
        return Vec::new();
    }

    let mut target_set: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(targets.len() * 2, U64BuildHasher::default());
    for &target in targets {
        target_set.insert(target);
    }

    let mut bridge_costs: HashMap<u64, Vec<(u16, usize)>, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(512, U64BuildHasher::default());

    for (t_idx, collector) in collectors.iter().enumerate() {
        let Ok(t_idx_u16) = u16::try_from(t_idx) else {
            break;
        };
        for path in &collector.alts {
            for step in &path.steps {
                let b_val = step.out;
                if target_set.contains(&b_val) {
                    continue;
                }
                let Some(loc) = scratch.lookup(b_val) else {
                    continue;
                };
                if !matches!(loc, ValLoc::F1(_) | ValLoc::F2(_)) {
                    continue;
                }
                if let Some(with_b) = exact_cost_with_bridge(scratch, path, b_val) {
                    let entries = bridge_costs.entry(b_val).or_default();
                    if let Some(existing) = entries.iter_mut().find(|(idx, _)| *idx == t_idx_u16) {
                        existing.1 = existing.1.min(with_b);
                    } else {
                        entries.push((t_idx_u16, with_b));
                    }
                }
            }
        }
    }

    // Seed candidate bridges from B1 overlaps on unreached targets plus minimal stratified
    // F1/F2 fallbacks only when discovery paths and B1 overlaps leave < 8 candidates.
    let unreached_count = collectors
        .iter()
        .filter(|c| c.best_cost == usize::MAX)
        .count();
    if unreached_count >= 2 {
        let mut b1_overlaps: HashMap<u64, u32, U64BuildHasher> =
            HashMap::with_capacity_and_hasher(128, U64BuildHasher::default());
        for (t_idx, &target) in targets.iter().take(32).enumerate() {
            if collectors[t_idx].best_cost < usize::MAX
                || target == 0
                || target > scratch.value_limit
            {
                continue;
            }
            for &p_val in &scratch.sorted_pool {
                for (u_val, _, _) in b1_single(target, p_val, scratch.value_limit) {
                    if !target_set.contains(&u_val)
                        && let Some(loc) = scratch.lookup(u_val)
                    {
                        match loc {
                            ValLoc::F1(_) => {
                                *b1_overlaps.entry(u_val).or_default() += 1;
                            }
                            ValLoc::F2(idx) => {
                                *b1_overlaps.entry(u_val).or_default() += 1;
                                let p_f1 =
                                    scratch.f1[scratch.f2[idx as usize].parent_f1_idx as usize].val;
                                if !target_set.contains(&p_f1) && !scratch.is_in_pool(p_f1) {
                                    *b1_overlaps.entry(p_f1).or_default() += 1;
                                }
                            }
                            ValLoc::Pool(_) => {}
                        }
                    }
                }
            }
        }
        let mut ranked_overlaps: Vec<(u32, u64)> = b1_overlaps
            .into_iter()
            .filter(|&(_, cnt)| cnt >= 2)
            .map(|(v, cnt)| (cnt, v))
            .collect();
        ranked_overlaps.sort_unstable_by(|lhs, rhs| rhs.cmp(lhs));
        for (_, val) in ranked_overlaps.into_iter().take(64) {
            bridge_costs.entry(val).or_default();
        }
    }

    if bridge_costs.len() < 8 {
        let mut f1_buckets: [Option<u64>; 64] = [None; 64];
        for entry in &scratch.f1 {
            if !target_set.contains(&entry.val) {
                let b = (64 - entry.val.leading_zeros()).min(63) as usize;
                if f1_buckets[b].is_none() {
                    f1_buckets[b] = Some(entry.val);
                }
            }
        }
        for val in f1_buckets.into_iter().flatten().take(24) {
            bridge_costs.entry(val).or_default();
        }
        let step_stride = (scratch.f2.len() / 16).max(1);
        for entry in scratch.f2.iter().step_by(step_stride).take(16) {
            if !target_set.contains(&entry.val) {
                bridge_costs.entry(entry.val).or_default();
            }
        }
    }

    // Also probe single-step B1(t, bridge) for unreached or high-cost targets on candidate bridges.
    let mut votes = Vec::new();
    for (b_val, mut helped_map) in bridge_costs {
        let Some(loc) = scratch.lookup(b_val) else {
            continue;
        };
        let step_cost = loc.depth();
        if step_cost == 0 || step_cost > 2 {
            continue;
        }
        let mut b_steps_small: SmallVec<[PathStep; 8]> = SmallVec::new();
        if !materialize_from_scratch(scratch, b_val, &mut b_steps_small)
            || b_steps_small.len() != usize::from(step_cost)
        {
            continue;
        }
        let mut bridge_steps: SmallVec<[PathStep; 2]> = SmallVec::new();
        for step in b_steps_small {
            bridge_steps.push(step);
        }

        // Check direct 1-step finish t = b op p or 2-step b op p_1 op p_2 on other targets.
        for (t_idx, &target) in targets.iter().enumerate() {
            let Ok(t_idx_u16) = u16::try_from(t_idx) else {
                break;
            };
            if target == 0 || target > scratch.value_limit || scratch.is_in_pool(target) {
                continue;
            }
            if one_step_from(scratch, b_val, target).is_some() {
                if let Some(existing) = helped_map.iter_mut().find(|(idx, _)| *idx == t_idx_u16) {
                    existing.1 = existing.1.min(1);
                } else {
                    helped_map.push((t_idx_u16, 1));
                }
                continue;
            }
            let mut found_two_step = false;
            for &p_val in &scratch.sorted_pool {
                for (u_val, _, _) in b1_single(target, p_val, scratch.value_limit) {
                    if one_step_from(scratch, b_val, u_val).is_some() {
                        if let Some(existing) =
                            helped_map.iter_mut().find(|(idx, _)| *idx == t_idx_u16)
                        {
                            existing.1 = existing.1.min(2);
                        } else {
                            helped_map.push((t_idx_u16, 2));
                        }
                        found_two_step = true;
                        break;
                    }
                }
                if found_two_step {
                    break;
                }
            }
        }

        helped_map.sort_unstable_by_key(|(idx, _)| *idx);
        let mut helped_targets = SmallVec::new();
        let mut total_saved_ops = 0u32;
        for (t_idx_u16, with_b) in helped_map {
            let ind_cost = if collectors[t_idx_u16 as usize].best_cost == usize::MAX {
                8usize
            } else {
                collectors[t_idx_u16 as usize].best_cost
            };
            if ind_cost > with_b {
                helped_targets.push(t_idx_u16);
                total_saved_ops += u32::try_from(ind_cost - with_b).unwrap_or(u32::MAX);
            }
        }
        if helped_targets.len() < 2 {
            continue;
        }
        let net_savings = total_saved_ops.cast_signed() - i32::from(step_cost);
        if net_savings <= 0 {
            continue;
        }
        let novelty_bonus = if scratch.pool_histogram.is_empty_bucket(b_val) {
            0.05
        } else {
            0.0
        };
        let score = f64::from(net_savings) + novelty_bonus;
        votes.push(BridgeVote {
            value: b_val,
            steps: bridge_steps,
            step_cost,
            helped_targets,
            total_saved_ops,
            net_savings,
            score,
        });
    }

    votes.sort_by(|lhs, rhs| {
        rhs.net_savings
            .cmp(&lhs.net_savings)
            .then_with(|| rhs.score.total_cmp(&lhs.score))
            .then_with(|| lhs.step_cost.cmp(&rhs.step_cost))
            .then_with(|| rhs.value.cmp(&lhs.value))
    });
    votes.truncate(config.max_bridges);
    votes
}

/// Builds frontiers once and synthesizes all `targets` sequentially using reusable scratch buffers.
pub fn search_batch(
    pool: &[u64],
    targets: &[u64],
    value_limit: u64,
    config: &MitmConfig,
    scratch: &mut FrontierScratch,
) -> BatchSynthesisResult {
    build_frontiers(pool, value_limit, scratch);
    if config.enable_extra_topologies {
        scratch.ensure_f2_sorted();
    }
    let mut tscratch = TargetScratch::default();
    let mut collectors = Vec::with_capacity(targets.len());
    for &target in targets {
        collectors.push(search_target_internal(
            scratch,
            target,
            config,
            &mut tscratch,
        ));
    }
    let bridges = harvest_bridges(scratch, targets, &collectors, config);
    let paths = collectors
        .into_iter()
        .map(PathCollector::take_best)
        .collect();
    BatchSynthesisResult { paths, bridges }
}

/// Builds frontiers once into `scratch`, then synthesizes all `targets` in parallel with Rayon.
pub fn search_batch_parallel(
    pool: &[u64],
    targets: &[u64],
    value_limit: u64,
    config: &MitmConfig,
    scratch: &mut FrontierScratch,
) -> BatchSynthesisResult {
    build_frontiers(pool, value_limit, scratch);
    if config.enable_extra_topologies {
        scratch.ensure_f2_sorted();
    }
    let shared_scratch: &FrontierScratch = scratch;
    let collectors: Vec<PathCollector> = targets
        .par_iter()
        .map_init(TargetScratch::default, |tscratch, &target| {
            search_target_internal(shared_scratch, target, config, tscratch)
        })
        .collect();
    let bridges = harvest_bridges(shared_scratch, targets, &collectors, config);
    let paths = collectors
        .into_iter()
        .map(PathCollector::take_best)
        .collect();
    BatchSynthesisResult { paths, bridges }
}
