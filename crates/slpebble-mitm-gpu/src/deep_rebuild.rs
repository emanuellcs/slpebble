//! Deep-rebuild search engines implementing `(2,2)` lateral split and 3-step Horner chains
//! with exact CPU reference implementations, provenance reconstruction, and shared GPU helpers.

use hashbrown::{HashMap, HashSet};
use slpebble_core::zobrist::splitmix64;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{FrontierScratch, PathStep, U64BuildHasher, ValLoc, build_frontiers};

use crate::reciprocal::MAX_DIVISOR_60;

/// Sentinel `c_idx` emitted by `deep_rebuild_horner` for direct 3-op hits (`s = y1 in E1`).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const HORNER_NO_C_SENTINEL: u32 = 0xFFFF;
/// Sentinel `inv3` emitted by `deep_rebuild_horner` for direct 3-op hits.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const HORNER_NO_INV3_SENTINEL: u32 = 0xFF;

/// Topology family producing a [`DeepRebuildHit`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeepRebuildKind {
    /// Direct depth `1..=2` hit in `F1 U F2`.
    Direct,
    /// `(2,2)` lateral split `X = d_1 op d_2` with `d_1, d_2 in E_{<=2}(V_keep)`.
    Lateral22,
    /// Horner chain `X = ((s op_3 c) op_2 b) op_1 a` with `a, b, c in V_keep`, `s in E_{<=1}`.
    Horner,
}

/// Verified deep-rebuild sequence reconstructing a target value from `v_keep`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepRebuildHit {
    /// Search topology that generated `steps`.
    pub kind: DeepRebuildKind,
    /// Forward-ordered legal arithmetic steps reconstructing `target` from `v_keep`.
    pub steps: Vec<PathStep>,
}

/// Configuration budgets for [`CpuDeepRebuilder`] and feature-gated `CudaDeepRebuilder`.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepRebuildConfig {
    /// Maximum stratified `v_keep` subpool size used to build `E_{<=2}` for `(2,2)` lateral split.
    pub max_pool_22: usize,
    /// Maximum `E_{<=2}` scan entries examined in `(2,2)` lateral split.
    pub max_e2_scan: usize,
    /// Maximum stratified `v_keep` subpool size used in Horner chain search.
    pub max_pool_horner: usize,
    /// Maximum level-1 Horner states (`y2`) expanded to level 2.
    pub max_y2_expand: usize,
    /// Maximum level-2 Horner states (`y1`) expanded to level 3 on CPU.
    pub max_y1_expand: usize,
    /// Maximum deduplicated hits returned per call.
    pub max_results: usize,
    /// Enable `(2,2)` lateral split search.
    pub enable_lateral_22: bool,
    /// Enable 3-step Horner chain search.
    pub enable_horner: bool,
}

impl Default for DeepRebuildConfig {
    fn default() -> Self {
        Self::fast_cpu()
    }
}

impl DeepRebuildConfig {
    /// Low-latency CPU budget suited for inner `triwalk` cone rebuilds.
    #[must_use]
    pub const fn fast_cpu() -> Self {
        Self {
            max_pool_22: 20,
            max_e2_scan: 2_048,
            max_pool_horner: 20,
            max_y2_expand: 32,
            max_y1_expand: 64,
            max_results: 4,
            enable_lateral_22: true,
            enable_horner: true,
        }
    }

    /// Uncapped CPU configuration for exact differential testing on small pools.
    #[must_use]
    pub const fn exact_cpu() -> Self {
        Self {
            max_pool_22: usize::MAX,
            max_e2_scan: usize::MAX,
            max_pool_horner: usize::MAX,
            max_y2_expand: usize::MAX,
            max_y1_expand: usize::MAX,
            max_results: 64,
            enable_lateral_22: true,
            enable_horner: true,
        }
    }

    /// High-throughput GPU budget sized for `__shared__` memory Horner chains and L2 Bloom scans.
    #[must_use]
    pub const fn gpu_default() -> Self {
        Self {
            max_pool_22: 56,
            max_e2_scan: 131_072,
            max_pool_horner: 192,
            max_y2_expand: 1_024,
            max_y1_expand: usize::MAX,
            max_results: 8,
            enable_lateral_22: true,
            enable_horner: true,
        }
    }
}

/// Deterministic CPU reference engine for `(2,2)` lateral split and Horner chain deep rebuild.
#[derive(Clone, Copy, Debug)]
pub struct CpuDeepRebuilder {
    /// Search budgets and enabled topologies.
    pub config: DeepRebuildConfig,
}

impl Default for CpuDeepRebuilder {
    fn default() -> Self {
        Self::new(DeepRebuildConfig::fast_cpu())
    }
}

impl CpuDeepRebuilder {
    /// Creates a CPU deep rebuilder configured with `config`.
    #[must_use]
    pub const fn new(config: DeepRebuildConfig) -> Self {
        Self { config }
    }

    /// Searches for replacement paths up to `max_steps` reconstructing `target` from `v_keep`.
    #[must_use]
    pub fn rebuild(
        &self,
        v_keep: &[u64],
        target: u64,
        value_limit: u64,
        max_steps: usize,
    ) -> Vec<DeepRebuildHit> {
        let mut scratch = FrontierScratch::with_capacity(4_096);
        self.rebuild_with_scratch(v_keep, target, value_limit, max_steps, &mut scratch)
    }

    /// Runs deep rebuild reusing an existing [`FrontierScratch`] buffer to avoid allocations.
    pub fn rebuild_with_scratch(
        &self,
        v_keep: &[u64],
        target: u64,
        value_limit: u64,
        max_steps: usize,
        scratch: &mut FrontierScratch,
    ) -> Vec<DeepRebuildHit> {
        let max_legal = value_limit.min(MAX_DIVISOR_60);
        if target == 0
            || target > max_legal
            || max_steps == 0
            || v_keep.is_empty()
            || self.config.max_results == 0
        {
            return Vec::new();
        }
        if v_keep.contains(&target) {
            return Vec::new();
        }

        let subpool_22 = select_rebuild_subpool(v_keep, target, max_legal, self.config.max_pool_22);
        if subpool_22.is_empty() {
            return Vec::new();
        }
        build_frontiers(&subpool_22, value_limit, scratch);

        let mut hits: Vec<DeepRebuildHit> = Vec::new();
        let mut seen_steps: HashSet<Vec<PathStep>> = HashSet::new();
        let mut emitted: HashSet<u64, U64BuildHasher> = HashSet::default();
        let mut step_buf: Vec<PathStep> = Vec::with_capacity(8);

        let mut record_hit = |kind: DeepRebuildKind, steps: Vec<PathStep>| {
            if !steps.is_empty()
                && steps.len() <= max_steps
                && verify_steps_from_vkeep(v_keep, &steps, target, value_limit, max_steps)
                && seen_steps.insert(steps.clone())
            {
                hits.push(DeepRebuildHit { kind, steps });
            }
        };

        // Direct depth 1..=2 check inside the built frontier.
        if let Some(loc) = scratch.lookup(target)
            && loc.depth() > 0
        {
            emitted.clear();
            step_buf.clear();
            if materialize_from_frontier(scratch, target, &mut emitted, &mut step_buf) {
                record_hit(DeepRebuildKind::Direct, step_buf.clone());
            }
        }

        // `(2,2)` lateral split: target = d1 op d2 for d1, d2 in E_{<=2}(subpool_22).
        if self.config.enable_lateral_22 && max_steps >= 2 {
            let scan_vals = collect_stratified_frontier(scratch, self.config.max_e2_scan);
            let mut lat_count = 0usize;
            for &d in &scan_vals {
                if d == 0 || d > max_legal {
                    continue;
                }
                let candidates = lateral_candidates(d, target, value_limit);
                for (op, left, right, other) in candidates {
                    if !scratch.val_map.contains_key(&other) {
                        continue;
                    }
                    emitted.clear();
                    step_buf.clear();
                    if materialize_from_frontier(scratch, left, &mut emitted, &mut step_buf)
                        && materialize_from_frontier(scratch, right, &mut emitted, &mut step_buf)
                    {
                        step_buf.push(PathStep {
                            op,
                            left,
                            right,
                            out: target,
                        });
                        if step_buf.len() <= max_steps {
                            record_hit(DeepRebuildKind::Lateral22, step_buf.clone());
                            lat_count += 1;
                            if self.config.max_results != usize::MAX
                                && lat_count >= self.config.max_results.saturating_mul(4)
                            {
                                break;
                            }
                        }
                    }
                }
                if self.config.max_results != usize::MAX
                    && lat_count >= self.config.max_results.saturating_mul(4)
                {
                    break;
                }
            }
        }

        // xinzex Horner chain: X = ((s op3 c) op2 b) op1 a, a/b/c in V_keep, s in E_{<=1}(V_keep).
        if self.config.enable_horner && max_steps >= 2 {
            let subpool_h =
                select_rebuild_subpool(v_keep, target, max_legal, self.config.max_pool_horner);
            if !subpool_h.is_empty() {
                let e1_map = build_e1_map(&subpool_h, value_limit);
                let mut horner_found = run_horner_cpu(
                    &subpool_h,
                    &e1_map,
                    target,
                    value_limit,
                    max_steps,
                    self.config,
                );
                for steps in horner_found.drain(..) {
                    record_hit(DeepRebuildKind::Horner, steps);
                }
            }
        }

        hits.sort_by_key(|h| (h.steps.len(), h.kind));
        hits.truncate(self.config.max_results);
        hits
    }
}

/// Origin of a value inside `E_{<=1}(V_keep)`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum E1Origin {
    InV,
    Step(PathStep),
}

/// Builds the exact `E_{<=1}(V_keep)` map including implicit `1 = r / r` for any `r >= 2`.
pub(crate) fn build_e1_map(
    v_keep: &[u64],
    value_limit: u64,
) -> HashMap<u64, E1Origin, U64BuildHasher> {
    let mut map: HashMap<u64, E1Origin, U64BuildHasher> = HashMap::with_capacity_and_hasher(
        v_keep.len().saturating_mul(v_keep.len()).min(131_072),
        U64BuildHasher::default(),
    );
    for &v in v_keep {
        if v >= 1 && v <= value_limit {
            map.insert(v, E1Origin::InV);
        }
    }
    let n = v_keep.len();
    for i in 0..n {
        let a = v_keep[i];
        let add_lim = value_limit - a;
        let mul_lim = value_limit / a;
        if a <= add_lim {
            map.entry(a + a).or_insert(E1Origin::Step(PathStep {
                op: Op::Add,
                left: a,
                right: a,
                out: a + a,
            }));
        }
        if a >= 2 && a <= mul_lim {
            map.entry(a * a).or_insert(E1Origin::Step(PathStep {
                op: Op::Mul,
                left: a,
                right: a,
                out: a * a,
            }));
        }
        if a >= 2 {
            map.entry(1).or_insert(E1Origin::Step(PathStep {
                op: Op::Div,
                left: a,
                right: a,
                out: 1,
            }));
        }
        for &b in &v_keep[(i + 1)..] {
            if b <= add_lim {
                map.entry(a + b).or_insert(E1Origin::Step(PathStep {
                    op: Op::Add,
                    left: a,
                    right: b,
                    out: a + b,
                }));
            }
            map.entry(b - a).or_insert(E1Origin::Step(PathStep {
                op: Op::Sub,
                left: b,
                right: a,
                out: b - a,
            }));
            if a >= 2 && b <= mul_lim {
                map.entry(a * b).or_insert(E1Origin::Step(PathStep {
                    op: Op::Mul,
                    left: a,
                    right: b,
                    out: a * b,
                }));
            }
            if b.is_multiple_of(a) {
                map.entry(b / a).or_insert(E1Origin::Step(PathStep {
                    op: Op::Div,
                    left: b,
                    right: a,
                    out: b / a,
                }));
            }
        }
    }
    map
}

#[derive(Clone, Copy, Debug)]
struct Y2Entry {
    val: u64,
    a_val: u64,
    inv1: u8,
    exact_div: bool,
}

#[derive(Clone, Copy, Debug)]
struct Y1Entry {
    val: u64,
    a_val: u64,
    b_val: u64,
    inv1: u8,
    inv2: u8,
    y2_val: u64,
}

fn push_e1_origin(
    e1_map: &HashMap<u64, E1Origin, U64BuildHasher>,
    s_val: u64,
    steps: &mut Vec<PathStep>,
) -> bool {
    match e1_map.get(&s_val).copied() {
        Some(E1Origin::InV) => true,
        Some(E1Origin::Step(stp)) => {
            steps.push(stp);
            true
        }
        None => false,
    }
}

fn run_horner_cpu(
    subpool: &[u64],
    e1_map: &HashMap<u64, E1Origin, U64BuildHasher>,
    target: u64,
    value_limit: u64,
    max_steps: usize,
    cfg: DeepRebuildConfig,
) -> Vec<Vec<PathStep>> {
    let mut out = Vec::new();
    let mut y2_list: Vec<Y2Entry> = Vec::with_capacity(subpool.len() * 4);
    let mut seen_y2: HashSet<u64, U64BuildHasher> = HashSet::default();

    for &a in subpool {
        let (invs, cnt) = inverse_predecessors(target, a, value_limit);
        for &(inv1, y2) in &invs[..cnt] {
            if seen_y2.insert(y2) {
                y2_list.push(Y2Entry {
                    val: y2,
                    a_val: a,
                    inv1,
                    exact_div: inv1 == 3 || inv1 == 5,
                });
            }
            if max_steps >= 2 && e1_map.contains_key(&y2) {
                let mut steps = Vec::with_capacity(3);
                if push_e1_origin(e1_map, y2, &mut steps) {
                    steps.push(forward_step_from_inv(inv1, y2, a, target));
                    if steps.len() <= max_steps {
                        out.push(steps);
                    }
                }
            }
        }
    }

    if max_steps < 3 {
        return out;
    }

    y2_list.sort_unstable_by_key(|e| (!e.exact_div, 64 - e.val.leading_zeros(), e.val));
    y2_list.truncate(cfg.max_y2_expand);

    let mut y1_list: Vec<Y1Entry> = Vec::with_capacity(y2_list.len().min(256) * 4);
    let mut seen_y1: HashSet<u64, U64BuildHasher> = HashSet::default();

    for &ye in &y2_list {
        for &b in subpool {
            let (invs, cnt) = inverse_predecessors(ye.val, b, value_limit);
            for &(inv2, y1) in &invs[..cnt] {
                if seen_y1.insert(y1) {
                    y1_list.push(Y1Entry {
                        val: y1,
                        a_val: ye.a_val,
                        b_val: b,
                        inv1: ye.inv1,
                        inv2,
                        y2_val: ye.val,
                    });
                }
                if e1_map.contains_key(&y1) {
                    let mut steps = Vec::with_capacity(4);
                    if push_e1_origin(e1_map, y1, &mut steps) {
                        steps.push(forward_step_from_inv(inv2, y1, b, ye.val));
                        steps.push(forward_step_from_inv(ye.inv1, ye.val, ye.a_val, target));
                        if steps.len() <= max_steps {
                            out.push(steps);
                            if cfg.max_results != usize::MAX
                                && out.len() >= cfg.max_results.saturating_mul(4)
                            {
                                return out;
                            }
                        }
                    }
                }
            }
        }
    }

    if max_steps < 4 {
        return out;
    }

    y1_list.sort_unstable_by_key(|e| (64 - e.val.leading_zeros(), e.val));
    y1_list.truncate(cfg.max_y1_expand);

    for &y1e in &y1_list {
        for &c in subpool {
            let (invs, cnt) = inverse_predecessors(y1e.val, c, value_limit);
            for &(inv3, s_val) in &invs[..cnt] {
                if e1_map.contains_key(&s_val) {
                    let mut steps = Vec::with_capacity(5);
                    if push_e1_origin(e1_map, s_val, &mut steps) {
                        steps.push(forward_step_from_inv(inv3, s_val, c, y1e.val));
                        steps.push(forward_step_from_inv(
                            y1e.inv2, y1e.val, y1e.b_val, y1e.y2_val,
                        ));
                        steps.push(forward_step_from_inv(
                            y1e.inv1, y1e.y2_val, y1e.a_val, target,
                        ));
                        if steps.len() <= max_steps {
                            out.push(steps);
                            if cfg.max_results != usize::MAX
                                && out.len() >= cfg.max_results.saturating_mul(4)
                            {
                                return out;
                            }
                        }
                    }
                }
            }
        }
    }

    out
}

/// Computes the 6 legal 1-step inverse predecessors of `cur` using operand `v` in `V_keep`.
/// Codes `0..=5` match `horner_inv_branch` in `kernels/deep_rebuild.cu` bit-for-bit.
#[must_use]
pub fn inverse_predecessors(cur: u64, v: u64, value_limit: u64) -> ([(u8, u64); 6], usize) {
    let mut out = [(0u8, 0u64); 6];
    let mut cnt = 0usize;
    if cur == 0 || v == 0 || cur > value_limit || v > value_limit {
        return (out, 0);
    }
    if cur > v {
        out[cnt] = (0, cur - v);
        cnt += 1;
    }
    if v <= value_limit - cur {
        out[cnt] = (1, cur + v);
        cnt += 1;
    }
    if v > cur {
        out[cnt] = (2, v - cur);
        cnt += 1;
    }
    if v >= 2 && cur > v && cur.is_multiple_of(v) {
        let q = cur / v;
        if q >= 2 {
            out[cnt] = (3, q);
            cnt += 1;
        }
    }
    if v >= 2
        && let Some(prod) = checked_apply(Op::Mul, cur, v, value_limit)
    {
        out[cnt] = (4, prod);
        cnt += 1;
    }
    if cur >= 2 && v > cur && v.is_multiple_of(cur) {
        out[cnt] = (5, v / cur);
        cnt += 1;
    }
    (out, cnt)
}

/// Maps an inverse branch code (`0..=5`) back to its legal forward [`PathStep`].
#[must_use]
pub const fn forward_step_from_inv(inv_code: u8, prev: u64, v: u64, out: u64) -> PathStep {
    match inv_code {
        0 => PathStep {
            op: Op::Add,
            left: prev,
            right: v,
            out,
        },
        1 => PathStep {
            op: Op::Sub,
            left: prev,
            right: v,
            out,
        },
        2 => PathStep {
            op: Op::Sub,
            left: v,
            right: prev,
            out,
        },
        3 => PathStep {
            op: Op::Mul,
            left: prev,
            right: v,
            out,
        },
        4 => PathStep {
            op: Op::Div,
            left: prev,
            right: v,
            out,
        },
        _ => PathStep {
            op: Op::Div,
            left: v,
            right: prev,
            out,
        },
    }
}

fn lateral_candidates(d: u64, target: u64, value_limit: u64) -> Vec<(Op, u64, u64, u64)> {
    let mut out = Vec::with_capacity(6);
    if d < target {
        let other = target - d;
        out.push((Op::Add, d, other, other));
    }
    if d > target {
        let other = d - target;
        out.push((Op::Sub, d, other, other));
    }
    if d <= value_limit - target {
        let other = target + d;
        out.push((Op::Sub, other, d, other));
    }
    if d >= 2 && target > d && target.is_multiple_of(d) {
        let other = target / d;
        if other >= 2 {
            out.push((Op::Mul, d, other, other));
        }
    }
    if d > target && d.is_multiple_of(target) {
        let other = d / target;
        if other >= 2 {
            out.push((Op::Div, d, other, other));
        }
    }
    if d >= 2
        && let Some(other) = checked_apply(Op::Mul, target, d, value_limit)
    {
        out.push((Op::Div, other, d, other));
    }
    out
}

/// Builds a `splitmix64` linear-probing open hash table matching `hash_table_contains_dev`.
#[must_use]
pub fn build_open_hash_table(keys: &[u64]) -> (Vec<u64>, u32) {
    let table_size = keys.len().saturating_mul(2).next_power_of_two().max(64);
    let mask = table_size - 1;
    let mut table = vec![0u64; table_size];
    for &key in keys {
        if key == 0 {
            continue;
        }
        let mut slot = (splitmix64(key) as usize) & mask;
        loop {
            let cur = table[slot];
            if cur == key || cur == 0 {
                table[slot] = key;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    (table, mask as u32)
}

/// Selects up to `cap` legal deduplicated values from `v_keep` preserving small constants,
/// scale neighbors of `target`, largest anchors, and stratified bit-buckets.
#[must_use]
pub fn select_rebuild_subpool(
    v_keep: &[u64],
    target: u64,
    value_limit: u64,
    cap: usize,
) -> Vec<u64> {
    if cap == 0 || value_limit == 0 {
        return Vec::new();
    }
    let mut unique: Vec<u64> = v_keep
        .iter()
        .copied()
        .filter(|&v| v >= 1 && v <= value_limit)
        .collect();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() <= cap {
        return unique;
    }

    let mut chosen: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(cap, U64BuildHasher::default());
    let mut out = Vec::with_capacity(cap);

    // 1. Smallest constants (enables +/-1, *2, /2, exact residue adjustments).
    let small_quota = (cap / 4).max(4).min(cap);
    for &v in unique.iter().take(small_quota) {
        if chosen.insert(v) {
            out.push(v);
        }
    }

    // 2. Largest anchors (enables top-down subtraction and quotient decomposition).
    let top_quota = (cap / 6).max(2);
    for &v in unique.iter().rev().take(top_quota) {
        if out.len() >= cap {
            break;
        }
        if chosen.insert(v) {
            out.push(v);
        }
    }

    // 3. Values closest in bit-length to `target` (improves quotient/difference proximity).
    if target > 0 && out.len() < cap {
        let t_bits = 64 - target.leading_zeros();
        let mut by_scale: Vec<(u32, u64)> = unique
            .iter()
            .filter(|v| !chosen.contains(*v))
            .map(|&v| {
                let vb = 64 - v.leading_zeros();
                (vb.abs_diff(t_bits), v)
            })
            .collect();
        by_scale.sort_unstable_by_key(|&(diff, v)| (diff, v));
        let near_quota = (cap / 4).max(2);
        for (_, v) in by_scale.into_iter().take(near_quota) {
            if out.len() >= cap {
                break;
            }
            if chosen.insert(v) {
                out.push(v);
            }
        }
    }

    // 4. Round-robin across remaining populated bit-length buckets.
    if out.len() < cap {
        let mut buckets: [Vec<u64>; 64] = std::array::from_fn(|_| Vec::new());
        for &v in &unique {
            if !chosen.contains(&v) {
                let b = (64 - v.leading_zeros()).min(63) as usize;
                buckets[b].push(v);
            }
        }
        let mut cursor = [0usize; 64];
        let mut advanced = true;
        while out.len() < cap && advanced {
            advanced = false;
            for (bi, bucket) in buckets.iter().enumerate() {
                if cursor[bi] < bucket.len() {
                    let v = bucket[cursor[bi]];
                    cursor[bi] += 1;
                    if chosen.insert(v) {
                        out.push(v);
                        advanced = true;
                        if out.len() >= cap {
                            break;
                        }
                    }
                }
            }
        }
    }

    out.sort_unstable();
    out
}

pub(crate) fn collect_stratified_frontier(scratch: &FrontierScratch, cap: usize) -> Vec<u64> {
    let total = scratch.sorted_pool.len() + scratch.f1.len() + scratch.f2.len();
    if cap == 0 || total == 0 {
        return Vec::new();
    }
    if total <= cap {
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&scratch.sorted_pool);
        out.extend(scratch.f1.iter().map(|e| e.val));
        out.extend(scratch.f2.iter().map(|e| e.val));
        return out;
    }

    let mut out = Vec::with_capacity(cap);
    for &v in &scratch.sorted_pool {
        if out.len() >= cap {
            return out;
        }
        out.push(v);
    }
    for e in &scratch.f1 {
        if out.len() >= cap {
            return out;
        }
        out.push(e.val);
    }
    let rem = cap - out.len();
    if rem == 0 || scratch.f2.is_empty() {
        return out;
    }
    let mut buckets: [Vec<u64>; 64] = std::array::from_fn(|_| Vec::new());
    let stride = (scratch.f2.len() / rem.saturating_mul(2)).max(1);
    for e in scratch.f2.iter().step_by(stride) {
        let b = (64 - e.val.leading_zeros()).min(63) as usize;
        buckets[b].push(e.val);
    }
    let mut cursor = [0usize; 64];
    let mut advanced = true;
    while out.len() < cap && advanced {
        advanced = false;
        for (bi, bucket) in buckets.iter().enumerate() {
            if cursor[bi] < bucket.len() {
                out.push(bucket[cursor[bi]]);
                cursor[bi] += 1;
                advanced = true;
                if out.len() >= cap {
                    break;
                }
            }
        }
    }
    out
}

/// Emits minimal deduplicated `F1`/`F2` provenance steps computing `val` from `scratch`,
/// automatically sharing any common `F1` intermediate already recorded in `emitted`.
pub(crate) fn materialize_from_frontier(
    scratch: &FrontierScratch,
    val: u64,
    emitted: &mut HashSet<u64, U64BuildHasher>,
    out: &mut Vec<PathStep>,
) -> bool {
    let Some(loc) = scratch.lookup(val) else {
        return false;
    };
    match loc {
        ValLoc::Pool(_) => true,
        ValLoc::F1(idx) => {
            if emitted.insert(val) {
                let entry = &scratch.f1[idx as usize];
                out.push(PathStep {
                    op: entry.op,
                    left: entry.left_val,
                    right: entry.right_val,
                    out: entry.val,
                });
            }
            true
        }
        ValLoc::F2(idx) => {
            if !emitted.insert(val) {
                return true;
            }
            let entry = &scratch.f2[idx as usize];
            let parent = &scratch.f1[entry.parent_f1_idx as usize];
            if emitted.insert(parent.val) {
                out.push(PathStep {
                    op: parent.op,
                    left: parent.left_val,
                    right: parent.right_val,
                    out: parent.val,
                });
            }
            let (left, right) = if entry.self_op {
                (parent.val, parent.val)
            } else if entry.parent_is_left {
                (parent.val, entry.other_val)
            } else {
                (entry.other_val, parent.val)
            };
            out.push(PathStep {
                op: entry.op,
                left,
                right,
                out: entry.val,
            });
            true
        }
    }
}

/// Verifies every step legally evaluates from `v_keep`, ends at `target`, and stays within `max_steps`.
pub(crate) fn verify_steps_from_vkeep(
    v_keep: &[u64],
    steps: &[PathStep],
    target: u64,
    value_limit: u64,
    max_steps: usize,
) -> bool {
    if steps.is_empty() || steps.len() > max_steps {
        return false;
    }
    let mut known: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(v_keep.len() + steps.len(), U64BuildHasher::default());
    known.extend(v_keep.iter().copied());
    for step in steps {
        if !known.contains(&step.left) || !known.contains(&step.right) {
            return false;
        }
        if checked_apply(step.op, step.left, step.right, value_limit) != Some(step.out) {
            return false;
        }
        known.insert(step.out);
    }
    known.contains(&target) && steps.last().is_some_and(|s| s.out == target)
}
