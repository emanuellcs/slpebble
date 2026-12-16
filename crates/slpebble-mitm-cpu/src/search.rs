//! Bidirectional MITM (Primitives A, B, D), affine scanner trait, and parallel batch synthesis.

use hashbrown::{HashMap, HashSet};
use rayon::prelude::*;
use slpebble_core::{Op, checked_apply};
use slpebble_num::{enumerate_divisors_into, factor_into, is_prime_u64, isqrt_u64};
use smallvec::SmallVec;

use crate::frontier::{b1_single, build_frontiers, collect_b1_into};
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
}

impl MitmConfig {
    /// Low-latency configuration suited for LNS cut repair and frequent inner loops.
    #[must_use]
    pub const fn fast_repair() -> Self {
        Self {
            max_depth: 4,
            exact_depth4: false,
            enable_factorization: true,
            max_divisors: 2_048,
            max_b1_factorizations: 16,
            enable_bridges: false,
            max_bridges: 0,
            keep_alt_paths: 1,
        }
    }

    /// Deep exhaustive CPU configuration enabling exact depth-4 search and Primitive D bridges.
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
        }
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
}

struct PathCollector {
    keep_cap: usize,
    max_alts_enabled: bool,
    alts: Vec<SynthesizedPath>,
    best_cost: usize,
}

impl PathCollector {
    fn new(keep_cap: usize) -> Self {
        let cap = keep_cap.max(1);
        Self {
            keep_cap: cap,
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
    let mut sub_collector = PathCollector::new(1);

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
                }
            }
            if !need_alts && collector.best_cost() <= 4 {
                return;
            }
        }
    }
}

fn try_divisor_pair_paths(
    scratch: &FrontierScratch,
    target: u64,
    cand_val: u64,
    tail_to_target: Option<PathStep>,
    config: &MitmConfig,
    tscratch: &mut TargetScratch,
    collector: &mut PathCollector,
) {
    if cand_val <= 3 || is_prime_u64(cand_val) {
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
            if let Some(end_step) = tail_to_target {
                collector.accept_with_prereqs(
                    scratch,
                    target,
                    &[div_d, quot_q],
                    &[mul_step, end_step],
                );
            } else {
                collector.accept_with_prereqs(scratch, target, &[div_d, quot_q], &[mul_step]);
            }
            continue;
        }

        if tail_to_target.is_none() && config.max_depth >= 6 {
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
    try_divisor_pair_paths(scratch, target, target, None, config, tscratch, collector);

    collect_b1_into(
        target,
        &scratch.sorted_pool,
        scratch.value_limit,
        &mut tscratch.b1_buf,
    );
    let b1_list: Vec<u64> = tscratch
        .b1_buf
        .iter()
        .copied()
        .filter(|&cand| cand > 3 && !is_prime_u64(cand))
        .take(config.max_b1_factorizations)
        .collect();

    for cand_val in b1_list {
        for &p_val in &scratch.sorted_pool {
            for (u_val, op, u_is_left) in b1_single(target, p_val, scratch.value_limit) {
                if u_val == cand_val {
                    let tail = step_from_u_and_x(cand_val, p_val, op, u_is_left, target);
                    try_divisor_pair_paths(
                        scratch,
                        target,
                        cand_val,
                        Some(tail),
                        config,
                        tscratch,
                        collector,
                    );
                    break;
                }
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
    let mut collector = PathCollector::new(config.keep_alt_paths);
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
        search_depth4_fast(scratch, target, &mut collector);
        if config.exact_depth4 && (collector.best_cost() > 4 || need_alts) {
            search_depth4_exact(scratch, target, need_alts, &mut collector);
        }
        if !need_alts && collector.best_cost() <= 4 {
            return collector;
        }
    }

    if config.enable_factorization && config.max_depth >= 3 && collector.best_cost() > 2 {
        search_primitive_b(scratch, target, config, tscratch, &mut collector);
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

    // Also probe single-step B1(t, bridge) for unreached or high-cost targets on already discovered bridges.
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
                        break;
                    }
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
