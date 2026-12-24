//! Backward Beam-Dictionary constructor operating over dynamic 0/1-op dictionaries `D = V U E1`.

use core::cmp::Reverse;

use hashbrown::{HashMap, HashSet};
use slpebble_core::zobrist::splitmix64;
use slpebble_core::{CandidateDag, MAX_INSTRUCTIONS, NodeKind, Op, Puzzle, checked_apply};
use slpebble_mitm_cpu::{PathStep, SynthesizedPath, TargetScratch, U64BuildHasher};
use slpebble_num::{
    enumerate_divisors_into, factor_into, find_simultaneous_diophantine_base, gcd_u64, icbrt_u64,
    is_prime_u64, isqrt_u64,
};
use smallvec::SmallVec;

use crate::builder::DagBuilder;
use crate::fingerprint::{ClusterKind, PuzzleProfile};

const SMALL_BITSET_LIMIT: u64 = 1_048_576;
const SMALL_BITSET_WORDS: usize = (SMALL_BITSET_LIMIT as usize) / 64;
const NO_PARENT: u32 = u32::MAX;

/// Ordering policy for sequencing required targets during beam-dictionary construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetOrder {
    /// Smallest to largest target values, populating small and medium dictionary blocks first.
    Ascending,
    /// Largest to smallest target values, creating high-bit intermediate hubs early.
    Descending,
    /// Cluster-grouped order prioritizing structured clusters before independent tails.
    ProfileOrdered,
    /// Deterministic PRNG target shuffle parameterized by `BeamDictConfig::seed`.
    SeededShuffle,
}

/// Configuration controlling a single Backward Beam-Dictionary construction pass.
#[derive(Clone, Debug)]
pub struct BeamDictConfig {
    /// Maximum active states kept per backward beam round.
    pub beam_width: usize,
    /// Maximum backward expansion rounds per target.
    pub max_rounds: usize,
    /// Target information rate `R` (bits/op in `[6.5, 9.5]`) weighting `log2(u) / R`.
    pub entropy_rate: f64,
    /// Optional cap on active dictionary base `V` (`None` keeps all committed values; `Some(k)` evicts non-anchors).
    pub active_v_window: Option<usize>,
    /// Maximum retained dictionary entries `|D| = |V U E1|` before stratified bit-bucket compaction.
    pub max_e1: usize,
    /// Maximum Pollard-Rho factorizations attempted per target search.
    pub factor_budget: usize,
    /// Maximum concurrent unresolved non-dictionary subgoals permitted per beam state.
    pub max_needs: usize,
    /// Maximum `E1` divisors inspected during modulo quotient-remainder scans per round.
    pub max_mod_scan: usize,
    /// Ordering applied to target synthesis.
    pub target_order: TargetOrder,
    /// When `true`, pre-seed a short squaring ladder on cold starts with small `S0`.
    pub warm_seed: bool,
    /// Penalty weight per step of age on reused historical `V` operands in full-`V` mode.
    pub span_weight: f32,
    /// Deterministic seed used for `TargetOrder::SeededShuffle`.
    pub seed: u64,
    /// Optional middle-layer hubs pre-seeded before initializing the main dictionary.
    pub preseed_hubs: SmallVec<[u64; 4]>,
    /// Provenance label recorded on finalized [`CandidateDag`] results.
    pub tag: &'static str,
}

impl Default for BeamDictConfig {
    fn default() -> Self {
        Self {
            beam_width: 48,
            max_rounds: 12,
            entropy_rate: 8.0,
            active_v_window: None,
            max_e1: 120_000,
            factor_budget: 24,
            max_needs: 4,
            max_mod_scan: 2_048,
            target_order: TargetOrder::Ascending,
            warm_seed: false,
            span_weight: 0.01,
            seed: 0,
            preseed_hubs: SmallVec::new(),
            tag: "beam_dict",
        }
    }
}

/// Configuration for generating a single randomized diverse `beam_dict` lineage.
#[derive(Clone, Copy, Debug)]
pub struct DiverseLineageConfig {
    /// Deterministic PRNG seed controlling ordering, width, entropy rate, window, and hubs.
    pub seed: u64,
    /// Upper bound on randomized beam width (clamped to `>= 64`).
    pub max_beam_width: usize,
    /// Include pairwise-GCD, smooth factor-base, and multi-anchor LLL hubs when seeding.
    pub allow_preseed: bool,
    /// Provenance tag stored on the returned [`CandidateDag`].
    pub tag: &'static str,
}

impl Default for DiverseLineageConfig {
    fn default() -> Self {
        Self {
            seed: 2026,
            max_beam_width: 192,
            allow_preseed: true,
            tag: "beam_dict_lineage",
        }
    }
}

/// Derivation status of a dictionary value inside `D = V U E1(V)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DictOrigin {
    /// Already materialized in the active DAG working set `V`.
    InV,
    /// Reachable in one legal operation from two values in active `V`.
    E1 {
        /// Arithmetic operator generating this dictionary value.
        op: Op,
        /// Left operand value in `V`.
        a: u64,
        /// Right operand value in `V`.
        b: u64,
    },
}

#[derive(Clone, Copy)]
struct SplitMixRng(u64);

impl SplitMixRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0xA076_1D64_78BD_642F)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        splitmix64(self.0)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Dynamic sorted 0/1-op dictionary `D = V U E1(V)` with incremental `E1` growth and non-FIFO eviction.
#[derive(Clone, Debug)]
pub struct DynamicDict {
    value_limit: u64,
    active_v_window: Option<usize>,
    max_e1: usize,
    max_mod_scan: usize,
    active_v: Vec<u64>,
    d_map: HashMap<u64, DictOrigin, U64BuildHasher>,
    d_sorted: Vec<u64>,
    d_is_v: Vec<u8>,
    e1_mod_scan: Vec<u64>,
    v_mul_probes: Vec<u64>,
    small_d_bits: Vec<u64>,
    usage_count: HashMap<u64, u32, U64BuildHasher>,
    last_used_step: HashMap<u64, u32, U64BuildHasher>,
    synced_pool_len: usize,
    step_clock: u32,
}

impl DynamicDict {
    /// Initializes a sorted dictionary from `builder.pool` under window and capacity limits.
    #[must_use]
    pub fn from_builder(
        builder: &DagBuilder<'_>,
        active_v_window: Option<usize>,
        max_e1: usize,
        max_mod_scan: usize,
    ) -> Self {
        let cap_hint = builder.pool.len().max(64);
        let e1_cap = max_e1.max(cap_hint).min(120_000);
        let mut dict = Self {
            value_limit: builder.puzzle.value_limit,
            active_v_window,
            max_e1: max_e1.max(16),
            max_mod_scan,
            active_v: Vec::with_capacity(cap_hint),
            d_map: HashMap::with_capacity_and_hasher(
                (e1_cap / 2).max(256),
                U64BuildHasher::default(),
            ),
            d_sorted: Vec::with_capacity(2_048),
            d_is_v: Vec::with_capacity(2_048),
            e1_mod_scan: Vec::with_capacity(max_mod_scan),
            v_mul_probes: Vec::with_capacity(256),
            small_d_bits: vec![0u64; SMALL_BITSET_WORDS],
            usage_count: HashMap::with_capacity_and_hasher(cap_hint, U64BuildHasher::default()),
            last_used_step: HashMap::with_capacity_and_hasher(cap_hint, U64BuildHasher::default()),
            synced_pool_len: 0,
            step_clock: 1,
        };

        let mut initial: Vec<u64> = builder.pool.clone();
        initial.sort_unstable();
        initial.dedup();
        if let Some(max_v) = active_v_window
            && initial.len() > max_v
        {
            dict.active_v = initial;
            let targets = builder.puzzle.required_targets();
            dict.compact_active_v(builder, max_v, &targets);
            let surviving = core::mem::take(&mut dict.active_v);
            for v in surviving {
                dict.insert_into_v_and_e1(v);
            }
        } else {
            for v in initial {
                dict.insert_into_v_and_e1(v);
            }
        }
        dict.synced_pool_len = builder.pool.len();
        dict.rebuild_sorted();
        dict
    }

    /// Returns the number of entries in `D = V U E1`.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.d_map.len()
    }

    /// Returns `true` when the dictionary is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.d_map.is_empty()
    }

    /// Active values in `V`.
    #[inline]
    #[must_use]
    pub fn active_v(&self) -> &[u64] {
        &self.active_v
    }

    /// Sorted ascending values in `D`.
    #[inline]
    #[must_use]
    pub fn d_sorted(&self) -> &[u64] {
        &self.d_sorted
    }

    /// Returns `true` if `v` is currently in `V`.
    #[inline]
    #[must_use]
    pub fn in_v(&self, v: u64) -> bool {
        matches!(self.d_map.get(&v), Some(DictOrigin::InV))
    }

    /// Returns `true` if `v` is present in `D = V U E1`.
    #[inline]
    #[must_use]
    pub fn in_d(&self, v: u64) -> bool {
        self.d_map.contains_key(&v)
    }

    /// Looks up the derivation origin of `v` in `D`.
    #[inline]
    #[must_use]
    pub fn origin(&self, v: u64) -> Option<DictOrigin> {
        self.d_map.get(&v).copied()
    }

    #[inline]
    fn small_bit_set(&self, v: u64) -> bool {
        if v == 0 {
            return false;
        }
        let idx = v as usize;
        ((self.small_d_bits[idx >> 6] >> (idx & 63)) & 1) != 0
    }

    #[inline]
    fn fast_in_d_small(&self, v: u64) -> bool {
        self.fast_origin_cost(v).is_some()
    }

    #[inline]
    fn fast_origin_cost(&self, v: u64) -> Option<u8> {
        if v == 0 {
            return None;
        }
        if v < SMALL_BITSET_LIMIT {
            let idx = v as usize;
            if ((self.small_d_bits[idx >> 6] >> (idx & 63)) & 1) == 0 {
                return None;
            }
        }
        self.d_map.get(&v).map(|orig| match orig {
            DictOrigin::InV => 0,
            DictOrigin::E1 { .. } => 1,
        })
    }

    #[inline]
    fn mark_small_bit(&mut self, v: u64) {
        if v > 0 && v < SMALL_BITSET_LIMIT {
            let idx = v as usize;
            self.small_d_bits[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    /// Inserts `v` into `V` and derives all new legal 1-step `E1` pairs `(v op u)` with `active_v`.
    pub fn insert_into_v_and_e1(&mut self, v: u64) {
        if v == 0 || v > self.value_limit {
            return;
        }
        let already_in_v = self.in_v(v);
        if already_in_v {
            return;
        }
        self.d_map.insert(v, DictOrigin::InV);
        self.mark_small_bit(v);
        self.active_v.push(v);

        let limit = self.value_limit;
        let len = self.active_v.len();
        for i in 0..len {
            let u = self.active_v[i];
            let (lo, hi) = if u <= v { (u, v) } else { (v, u) };

            if let Some(out) = checked_apply(Op::Add, lo, hi, limit)
                && !self.d_map.contains_key(&out)
            {
                self.d_map.insert(
                    out,
                    DictOrigin::E1 {
                        op: Op::Add,
                        a: lo,
                        b: hi,
                    },
                );
                self.mark_small_bit(out);
            }
            if hi > lo
                && let Some(out) = checked_apply(Op::Sub, hi, lo, limit)
                && !self.d_map.contains_key(&out)
            {
                self.d_map.insert(
                    out,
                    DictOrigin::E1 {
                        op: Op::Sub,
                        a: hi,
                        b: lo,
                    },
                );
                self.mark_small_bit(out);
            }
            if lo > 1
                && let Some(out) = checked_apply(Op::Mul, lo, hi, limit)
                && !self.d_map.contains_key(&out)
            {
                self.d_map.insert(
                    out,
                    DictOrigin::E1 {
                        op: Op::Mul,
                        a: lo,
                        b: hi,
                    },
                );
                self.mark_small_bit(out);
            }
            if u == v {
                if v >= 1
                    && !self.d_map.contains_key(&1)
                    && checked_apply(Op::Div, v, v, limit) == Some(1)
                {
                    self.d_map.insert(
                        1,
                        DictOrigin::E1 {
                            op: Op::Div,
                            a: v,
                            b: v,
                        },
                    );
                    self.mark_small_bit(1);
                }
            } else if lo > 1
                && hi.is_multiple_of(lo)
                && let Some(out) = checked_apply(Op::Div, hi, lo, limit)
                && !self.d_map.contains_key(&out)
            {
                self.d_map.insert(
                    out,
                    DictOrigin::E1 {
                        op: Op::Div,
                        a: hi,
                        b: lo,
                    },
                );
                self.mark_small_bit(out);
            }
        }

        if self.d_map.len() > self.max_e1 {
            self.compact_e1();
        }
    }

    /// Retains all `InV` values plus stratified small and bit-bucketed `E1` entries when `|D| > max_e1`.
    pub fn compact_e1(&mut self) {
        if self.d_map.len() <= self.max_e1 {
            return;
        }
        let mut inv_entries: Vec<(u64, DictOrigin)> = Vec::with_capacity(self.active_v.len());
        let mut small_e1: Vec<(u64, DictOrigin)> = Vec::new();
        let mut buckets: [Vec<(u64, DictOrigin)>; 64] = core::array::from_fn(|_| Vec::new());

        for (&val, &orig) in &self.d_map {
            match orig {
                DictOrigin::InV => inv_entries.push((val, orig)),
                DictOrigin::E1 { .. } => {
                    if val <= 4_096 {
                        small_e1.push((val, orig));
                    } else {
                        let b = (64 - val.leading_zeros()).min(63) as usize;
                        buckets[b].push((val, orig));
                    }
                }
            }
        }

        let target_total = ((self.max_e1 * 3) / 4).max(inv_entries.len());
        let e1_budget = target_total.saturating_sub(inv_entries.len());
        small_e1.sort_unstable_by_key(|&(v, _)| v);

        let small_cap = (self.max_e1 / 4).min(e1_budget);
        let mut kept: Vec<(u64, DictOrigin)> = Vec::with_capacity(inv_entries.len() + e1_budget);
        kept.extend(inv_entries);

        let small_taken = small_e1.len().min(small_cap);
        kept.extend(small_e1.drain(..small_taken));

        // Any E1 <= 4_096 beyond small_cap joins bit-bucket retention so no scale band is starved.
        for (val, orig) in small_e1 {
            let b = (64 - val.leading_zeros()).min(63) as usize;
            buckets[b].push((val, orig));
        }

        let rem_budget = e1_budget.saturating_sub(small_taken);
        let mut non_empty: SmallVec<[usize; 64]> = SmallVec::new();
        for (b, bucket) in buckets.iter_mut().enumerate() {
            if !bucket.is_empty() {
                bucket.sort_unstable_by_key(|&(v, _)| v);
                non_empty.push(b);
            }
        }

        if rem_budget > 0 && !non_empty.is_empty() {
            let mut quotas = vec![0usize; non_empty.len()];
            let base = rem_budget / non_empty.len();
            let mut extra = rem_budget % non_empty.len();
            let mut deficit = 0usize;

            for (idx, &b) in non_empty.iter().enumerate() {
                let mut q = base + usize::from(extra > 0);
                extra = extra.saturating_sub(1);
                if q > buckets[b].len() {
                    deficit += q - buckets[b].len();
                    q = buckets[b].len();
                }
                quotas[idx] = q;
            }
            while deficit > 0 {
                let mut gave = false;
                for (idx, &b) in non_empty.iter().enumerate() {
                    if deficit == 0 {
                        break;
                    }
                    if quotas[idx] < buckets[b].len() {
                        quotas[idx] += 1;
                        deficit -= 1;
                        gave = true;
                    }
                }
                if !gave {
                    break;
                }
            }

            for (idx, &b) in non_empty.iter().enumerate() {
                let q = quotas[idx];
                if q == 0 {
                    continue;
                }
                let blen = buckets[b].len();
                if q >= blen {
                    kept.extend_from_slice(&buckets[b]);
                } else if q == 1 {
                    kept.push(buckets[b][blen / 2]);
                } else {
                    for s in 0..q {
                        let pos = (s * (blen - 1)) / (q - 1);
                        kept.push(buckets[b][pos]);
                    }
                }
            }
        }

        self.d_map.clear();
        self.small_d_bits.fill(0);
        for (val, orig) in kept {
            self.d_map.insert(val, orig);
            self.mark_small_bit(val);
        }
    }

    fn compact_active_v(
        &mut self,
        builder: &DagBuilder<'_>,
        max_v: usize,
        remaining_targets: &[u64],
    ) {
        if self.active_v.len() <= max_v || max_v == 0 {
            return;
        }
        let mut valid: Vec<u64> = self
            .active_v
            .iter()
            .copied()
            .filter(|&v| v > 0 && v <= self.value_limit)
            .collect();
        valid.sort_unstable();
        valid.dedup();
        if valid.len() <= max_v {
            self.active_v = valid;
            return;
        }

        let mut fanout: HashMap<u64, u32, U64BuildHasher> =
            HashMap::with_capacity_and_hasher(builder.dag.nodes.len(), U64BuildHasher::default());
        for node in &builder.dag.nodes {
            if let NodeKind::Op { left, right, .. } = node.kind {
                let lv = builder.dag.nodes[left.index()].val;
                let rv = builder.dag.nodes[right.index()].val;
                *fanout.entry(lv).or_default() += 1;
                if rv != lv {
                    *fanout.entry(rv).or_default() += 1;
                }
            }
        }

        let rem_set: HashSet<u64, U64BuildHasher> = remaining_targets.iter().copied().collect();
        let utility = |v: u64| -> (u32, u32, u64) {
            let usage = self.usage_count.get(&v).copied().unwrap_or(0);
            let deg = fanout.get(&v).copied().unwrap_or(0);
            let target_bonus = if rem_set.contains(&v) {
                8
            } else if v >= 4 && remaining_targets.iter().any(|&t| t.is_multiple_of(v)) {
                4
            } else {
                0
            };
            let base_score = usage.saturating_add(deg).saturating_add(target_bonus);
            let adjusted = if v > (1u64 << 50) && usage == 0 {
                base_score.saturating_sub(2)
            } else {
                base_score
            };
            let recency = self.last_used_step.get(&v).copied().unwrap_or(0);
            (adjusted, recency, v)
        };

        let mut selected_set: HashSet<u64, U64BuildHasher> =
            HashSet::with_capacity_and_hasher(max_v * 2, U64BuildHasher::default());
        let mut out: Vec<u64> = Vec::with_capacity(max_v);
        let push_anchor =
            |v: u64, out: &mut Vec<u64>, set: &mut HashSet<u64, U64BuildHasher>| -> bool {
                if out.len() < max_v && valid.binary_search(&v).is_ok() && set.insert(v) {
                    out.push(v);
                    true
                } else {
                    false
                }
            };

        // 1. Preserve 1 and starting roots up to max_v / 4.
        push_anchor(1, &mut out, &mut selected_set);
        let root_cap = (max_v / 4).max(1);
        let mut roots_kept = 0usize;
        for &r in &builder.puzzle.starting_values {
            if roots_kept >= root_cap {
                break;
            }
            if push_anchor(r, &mut out, &mut selected_set) {
                roots_kept += 1;
            }
        }

        // 2. Preserve smallest constants (<= 32) up to max_v / 4.
        let small_cap = (max_v / 4).max(1);
        let mut small_kept = 0usize;
        for &v in &valid {
            if v > 32 || small_kept >= small_cap || out.len() >= max_v {
                break;
            }
            if push_anchor(v, &mut out, &mut selected_set) {
                small_kept += 1;
            }
        }

        // 3. Preserve top-2 largest scale anchors (including multi-scale hubs).
        let large_cap = 2.min(max_v);
        for &v in valid.iter().rev().take(large_cap) {
            push_anchor(v, &mut out, &mut selected_set);
        }

        // 4. Preserve one highest-utility anchor per 4-bit scale band, prioritizing 8..=52 bit bands.
        let mut buckets: [Vec<u64>; 16] = core::array::from_fn(|_| Vec::new());
        for &v in &valid {
            let bit_idx = (64 - v.leading_zeros()).saturating_sub(1);
            let b = (bit_idx / 4).min(15) as usize;
            buckets[b].push(v);
        }
        let mut populated: SmallVec<[usize; 16]> = SmallVec::new();
        for b in (2..=12).chain(0..=1).chain(13..=15) {
            if !buckets[b].is_empty() {
                buckets[b].sort_unstable_by_key(|&v| Reverse(utility(v)));
                populated.push(b);
            }
        }
        if !populated.is_empty() && out.len() < max_v {
            let rem = max_v - out.len();
            let take_n = populated.len().min(rem);
            for i in 0..take_n {
                let b = populated[(i * populated.len()) / take_n];
                if let Some(&cand) = buckets[b].iter().find(|&&v| !selected_set.contains(&v)) {
                    push_anchor(cand, &mut out, &mut selected_set);
                }
            }
        }

        // 5. Fill remaining slots by highest utility / non-anchor score, evicting lowest-utility values.
        if out.len() < max_v {
            let mut ranked: Vec<u64> = valid
                .into_iter()
                .filter(|v| !selected_set.contains(v))
                .collect();
            ranked.sort_unstable_by_key(|&v| Reverse(utility(v)));
            for v in ranked {
                if out.len() >= max_v {
                    break;
                }
                selected_set.insert(v);
                out.push(v);
            }
        }

        self.active_v = out;
    }

    /// Synchronizes committed DAG values from `builder`, records operand utility, handles
    /// non-FIFO window eviction if needed, and rebuilds sorted lookup views once.
    pub fn sync_from_builder(
        &mut self,
        builder: &DagBuilder<'_>,
        used_vals: &[u64],
        remaining_targets: &[u64],
    ) {
        self.step_clock = self.step_clock.saturating_add(1);
        for &u in used_vals {
            *self.usage_count.entry(u).or_default() += 1;
            self.last_used_step.insert(u, self.step_clock);
        }

        let new_slice = if builder.pool.len() >= self.synced_pool_len {
            &builder.pool[self.synced_pool_len..]
        } else {
            builder.pool.as_slice()
        };

        if let Some(max_v) = self.active_v_window {
            let mut added = false;
            for &v in new_slice {
                if v > 0 && v <= self.value_limit && !self.active_v.contains(&v) {
                    self.active_v.push(v);
                    added = true;
                }
            }
            if !added && self.active_v.len() <= max_v {
                self.synced_pool_len = builder.pool.len();
                return;
            }
            if self.active_v.len() > max_v {
                self.compact_active_v(builder, max_v, remaining_targets);
                let surviving = core::mem::take(&mut self.active_v);
                self.d_map.clear();
                self.small_d_bits.fill(0);
                for v in surviving {
                    self.insert_into_v_and_e1(v);
                }
            } else {
                let to_add: Vec<u64> = new_slice.to_vec();
                for v in to_add {
                    self.insert_into_v_and_e1(v);
                }
            }
        } else {
            let to_add: Vec<u64> = new_slice.to_vec();
            for v in to_add {
                self.insert_into_v_and_e1(v);
            }
        }

        self.synced_pool_len = builder.pool.len();
        self.rebuild_sorted();
    }

    /// Rebuilds sorted `d_sorted`, `d_is_v` flags, modulo divisors `e1_mod_scan`, and `v_mul_probes`.
    pub fn rebuild_sorted(&mut self) {
        self.active_v.sort_unstable();
        self.active_v.dedup();

        self.d_sorted.clear();
        self.d_sorted.extend(self.d_map.keys().copied());
        self.d_sorted.sort_unstable();

        self.d_is_v.clear();
        self.d_is_v.reserve(self.d_sorted.len());
        for val in &self.d_sorted {
            self.d_is_v.push(u8::from(matches!(
                self.d_map.get(val),
                Some(DictOrigin::InV)
            )));
        }

        self.e1_mod_scan.clear();
        self.v_mul_probes.clear();

        if self.active_v.len() <= 256 {
            for &v in &self.active_v {
                if v >= 2 {
                    self.v_mul_probes.push(v);
                }
            }
        } else {
            let mut v_buckets: [Vec<u64>; 64] = core::array::from_fn(|_| Vec::new());
            let mut included: HashSet<u64, U64BuildHasher> =
                HashSet::with_capacity_and_hasher(512, U64BuildHasher::default());
            for &v in &self.active_v {
                if v >= 2 {
                    let b = (64 - v.leading_zeros()).min(63) as usize;
                    v_buckets[b].push(v);
                }
            }
            for &v in self.active_v.iter().filter(|&&v| v >= 2).take(48) {
                if included.insert(v) {
                    self.v_mul_probes.push(v);
                }
            }
            for &v in self.active_v.iter().rev().filter(|&&v| v >= 2).take(48) {
                if included.insert(v) {
                    self.v_mul_probes.push(v);
                }
            }
            for bucket in &v_buckets {
                let len = bucket.len();
                if len == 0 || self.v_mul_probes.len() >= 256 {
                    continue;
                }
                for pos in [0usize, len / 2, len - 1] {
                    let v = bucket[pos];
                    if included.insert(v) {
                        self.v_mul_probes.push(v);
                        if self.v_mul_probes.len() >= 256 {
                            break;
                        }
                    }
                }
            }
            self.v_mul_probes.sort_unstable();
            self.v_mul_probes.dedup();
        }

        let mut mod_buckets: [Vec<u64>; 31] = core::array::from_fn(|_| Vec::new());

        for &val in &self.d_sorted {
            if matches!(self.d_map.get(&val), Some(DictOrigin::E1 { .. }))
                && (4..=(1u64 << 30)).contains(&val)
            {
                let b = (64 - val.leading_zeros()).min(30) as usize;
                mod_buckets[b].push(val);
            }
        }

        let fill_weighted_strided =
            |buckets: &[Vec<u64>], weights: &[usize], total_cap: usize, out: &mut Vec<u64>| {
                let active: SmallVec<[usize; 64]> = buckets
                    .iter()
                    .enumerate()
                    .filter(|&(idx, bk)| !bk.is_empty() && weights[idx] > 0)
                    .map(|(idx, _)| idx)
                    .collect();
                if active.is_empty() || total_cap == 0 {
                    return;
                }
                let weight_sum: usize = active.iter().map(|&idx| weights[idx]).sum();
                let mut quotas = vec![0usize; active.len()];
                let mut assigned = 0usize;
                for (pos, &idx) in active.iter().enumerate() {
                    let raw_q = (total_cap * weights[idx]) / weight_sum.max(1);
                    let q = raw_q.min(buckets[idx].len());
                    quotas[pos] = q;
                    assigned += q;
                }
                let mut deficit = total_cap.saturating_sub(assigned);
                while deficit > 0 {
                    let mut progressed = false;
                    for (pos, &idx) in active.iter().enumerate() {
                        if deficit == 0 {
                            break;
                        }
                        if quotas[pos] < buckets[idx].len() {
                            quotas[pos] += 1;
                            deficit -= 1;
                            progressed = true;
                        }
                    }
                    if !progressed {
                        break;
                    }
                }
                for (pos, &idx) in active.iter().enumerate() {
                    let q = quotas[pos];
                    let bucket = &buckets[idx];
                    if q == 0 {
                        continue;
                    }
                    if q >= bucket.len() {
                        out.extend_from_slice(bucket);
                    } else if q == 1 {
                        out.push(bucket[bucket.len() / 2]);
                    } else {
                        for i in 0..q {
                            let k = (i * (bucket.len() - 1)) / (q - 1);
                            out.push(bucket[k]);
                        }
                    }
                }
            };

        let high_mod_cap = (self.max_mod_scan / 8).min(256);
        let mut high_weights = [0usize; 31];
        for w in &mut high_weights[25..=30] {
            *w = 1;
        }
        fill_weighted_strided(
            &mod_buckets,
            &high_weights,
            high_mod_cap,
            &mut self.e1_mod_scan,
        );

        let rem_mod_cap = self.max_mod_scan.saturating_sub(self.e1_mod_scan.len());
        let mut low_weights = [0usize; 31];
        for (b, w) in low_weights.iter_mut().enumerate().take(25).skip(2) {
            *w = if (12..=22).contains(&b) { 2 } else { 1 };
        }
        fill_weighted_strided(
            &mod_buckets,
            &low_weights,
            rem_mod_cap,
            &mut self.e1_mod_scan,
        );
        self.e1_mod_scan.sort_unstable();
        self.e1_mod_scan.dedup();
    }
}

#[derive(Clone, Copy)]
struct StepNode {
    step: PathStep,
    parent: u32,
}

#[derive(Clone)]
struct BeamState {
    needs: SmallVec<[u64; 4]>,
    dict_leaves: SmallVec<[u64; 16]>,
    blocked: SmallVec<[u64; 20]>,
    head: u32,
    g: u16,
    span_penalty: f32,
    score: f64,
    last_family: u8,
}

#[derive(Clone)]
struct CandidateChild {
    state: BeamState,
    needs_hash: u64,
}

struct TopPairs<const N: usize> {
    items: [(u64, u64, u64); N],
    len: usize,
    worst_delta: u64,
    worst_idx: usize,
}

impl<const N: usize> TopPairs<N> {
    #[inline]
    fn new() -> Self {
        Self {
            items: [(u64::MAX, 0, 0); N],
            len: 0,
            worst_delta: 0,
            worst_idx: 0,
        }
    }

    #[inline]
    fn push(&mut self, delta: u64, a: u64, b: u64) {
        if N == 0 {
            return;
        }
        if self.len < N {
            let idx = self.len;
            self.items[idx] = (delta, a, b);
            if delta >= self.worst_delta {
                self.worst_delta = delta;
                self.worst_idx = idx;
            }
            self.len += 1;
            return;
        }
        if delta >= self.worst_delta {
            return;
        }
        self.items[self.worst_idx] = (delta, a, b);
        let mut max_d = 0u64;
        let mut max_i = 0usize;
        for (i, &(d, _, _)) in self.items.iter().enumerate() {
            if d >= max_d {
                max_d = d;
                max_i = i;
            }
        }
        self.worst_delta = max_d;
        self.worst_idx = max_i;
    }

    #[inline]
    fn slice(&self) -> &[(u64, u64, u64)] {
        &self.items[..self.len]
    }
}

struct SweepAccum {
    exact: SmallVec<[(u64, u64, u64); 8]>,
    top_both_v: TopPairs<4>,
    top_one_v: TopPairs<8>,
    top_any: TopPairs<8>,
}

impl SweepAccum {
    #[inline]
    fn new() -> Self {
        Self {
            exact: SmallVec::new(),
            top_both_v: TopPairs::new(),
            top_one_v: TopPairs::new(),
            top_any: TopPairs::new(),
        }
    }

    #[inline]
    fn record(&mut self, dict: &DynamicDict, delta: u64, left: u64, right: u64, v_flags: u8) {
        if delta == 0 {
            if self.exact.len() < 8 {
                self.exact.push((0, left, right));
            } else if let Some(slot) = self.exact.iter_mut().find(|entry| entry.0 != 0) {
                *slot = (0, left, right);
            }
        } else if delta < SMALL_BITSET_LIMIT && dict.small_bit_set(delta) && self.exact.len() < 8 {
            self.exact.push((delta, left, right));
        }
        if v_flags == 3 {
            self.top_both_v.push(delta, left, right);
        } else if v_flags != 0 {
            self.top_one_v.push(delta, left, right);
        } else {
            self.top_any.push(delta, left, right);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_moves(
        &self,
        op: Op,
        target: u64,
        cutoff: u64,
        state: &BeamState,
        dict: &DynamicDict,
        inv_r: f64,
        raw_buf: &mut Vec<RawMove>,
    ) {
        let emit_slice = |items: &[(u64, u64, u64)], allow_large: bool, buf: &mut Vec<RawMove>| {
            for &(delta, left, right) in items {
                if delta == 0 {
                    push_raw_move(
                        buf,
                        state,
                        dict,
                        PathStep {
                            op,
                            left,
                            right,
                            out: target,
                        },
                        None,
                        inv_r,
                    );
                } else if allow_large || delta < cutoff {
                    let mid_val = match op {
                        Op::Mul => left * right,
                        Op::Add => left + right,
                        Op::Sub => left - right,
                        Op::Div => unreachable!(),
                    };
                    let outer = if mid_val < target {
                        PathStep {
                            op: Op::Add,
                            left: mid_val,
                            right: delta,
                            out: target,
                        }
                    } else {
                        PathStep {
                            op: Op::Sub,
                            left: mid_val,
                            right: delta,
                            out: target,
                        }
                    };
                    push_raw_move(
                        buf,
                        state,
                        dict,
                        outer,
                        Some(PathStep {
                            op,
                            left,
                            right,
                            out: mid_val,
                        }),
                        inv_r,
                    );
                }
            }
        };

        emit_slice(&self.exact, true, raw_buf);
        emit_slice(self.top_both_v.slice(), false, raw_buf);
        emit_slice(self.top_one_v.slice(), false, raw_buf);
        emit_slice(self.top_any.slice(), false, raw_buf);
    }
}

fn sweep_two_ptr_mul(
    dict: &DynamicDict,
    state: &BeamState,
    target: u64,
    limit: u64,
    inv_r: f64,
    raw_buf: &mut Vec<RawMove>,
) {
    let d_sorted = &dict.d_sorted;
    let d_is_v = &dict.d_is_v;
    let d_len = d_sorted.len();
    let first_ge2 = d_sorted.partition_point(|&val| val < 2);
    if first_ge2 >= d_len {
        return;
    }

    let target_u128 = u128::from(target);
    let limit_u128 = u128::from(limit);
    let max_entry = u128::from(d_sorted[d_len - 1]);
    let mut lo_idx = first_ge2
        + d_sorted[first_ge2..].partition_point(|&val| u128::from(val) * max_entry < target_u128);
    if lo_idx > first_ge2 {
        lo_idx -= 1;
    }
    if lo_idx >= d_len {
        return;
    }
    let mut hi_idx = d_sorted
        .partition_point(|&val| u128::from(val) * u128::from(d_sorted[lo_idx]) <= limit_u128)
        .saturating_sub(1)
        .max(lo_idx)
        .min(d_len - 1);

    let mut acc = SweepAccum::new();
    while lo_idx <= hi_idx {
        let lhs = d_sorted[lo_idx];
        let rhs = d_sorted[hi_idx];
        let prod = u128::from(lhs) * u128::from(rhs);
        let flags = d_is_v[lo_idx] | (d_is_v[hi_idx] << 1);
        if prod <= target_u128 {
            acc.record(dict, target - (prod as u64), lhs, rhs, flags);
            lo_idx += 1;
        } else {
            if prod <= limit_u128 {
                acc.record(dict, (prod as u64) - target, lhs, rhs, flags);
            }
            if hi_idx == 0 {
                break;
            }
            hi_idx -= 1;
        }
    }

    acc.emit_moves(
        Op::Mul,
        target,
        target - (target >> 2),
        state,
        dict,
        inv_r,
        raw_buf,
    );
}

fn sweep_two_ptr_add(
    dict: &DynamicDict,
    state: &BeamState,
    target: u64,
    limit: u64,
    inv_r: f64,
    raw_buf: &mut Vec<RawMove>,
) {
    let d_sorted = &dict.d_sorted;
    let d_is_v = &dict.d_is_v;
    let d_len = d_sorted.len();
    if d_len == 0 {
        return;
    }

    let target_u128 = u128::from(target);
    let limit_u128 = u128::from(limit);
    let mut hi_idx = d_sorted.partition_point(|&val| val < limit).min(d_len - 1);
    let min_lo = target.saturating_sub(d_sorted[hi_idx]);
    let mut lo_idx = d_sorted
        .partition_point(|&val| val < min_lo)
        .saturating_sub(1)
        .min(hi_idx);

    let mut acc = SweepAccum::new();
    while lo_idx <= hi_idx {
        let lhs = d_sorted[lo_idx];
        let rhs = d_sorted[hi_idx];
        let sum = u128::from(lhs) + u128::from(rhs);
        let flags = d_is_v[lo_idx] | (d_is_v[hi_idx] << 1);
        if sum <= target_u128 {
            acc.record(dict, target - (sum as u64), lhs, rhs, flags);
            lo_idx += 1;
        } else {
            if sum <= limit_u128 {
                acc.record(dict, (sum as u64) - target, lhs, rhs, flags);
            }
            if hi_idx == 0 {
                break;
            }
            hi_idx -= 1;
        }
    }

    acc.emit_moves(
        Op::Add,
        target,
        target - (target >> 3),
        state,
        dict,
        inv_r,
        raw_buf,
    );
}

fn sweep_two_ptr_sub(
    dict: &DynamicDict,
    state: &BeamState,
    target: u64,
    inv_r: f64,
    raw_buf: &mut Vec<RawMove>,
) {
    let d_sorted = &dict.d_sorted;
    let d_is_v = &dict.d_is_v;
    let d_len = d_sorted.len();
    if d_len < 2 {
        return;
    }

    let mut hi_idx = d_sorted.partition_point(|&val| val < target).max(1);
    let mut lo_idx = 0usize;

    let mut acc = SweepAccum::new();
    while hi_idx < d_len {
        if lo_idx >= hi_idx {
            hi_idx += 1;
            continue;
        }
        let hi_val = d_sorted[hi_idx];
        let lo_val = d_sorted[lo_idx];
        let diff = hi_val - lo_val;
        let flags = d_is_v[hi_idx] | (d_is_v[lo_idx] << 1);
        if diff <= target {
            acc.record(dict, target - diff, hi_val, lo_val, flags);
            hi_idx += 1;
        } else {
            acc.record(dict, diff - target, hi_val, lo_val, flags);
            lo_idx += 1;
        }
    }

    acc.emit_moves(
        Op::Sub,
        target,
        target - (target >> 3),
        state,
        dict,
        inv_r,
        raw_buf,
    );
}

#[derive(Clone, Copy)]
struct RawMove {
    est: f64,
    outer: PathStep,
    inner: Option<PathStep>,
}

#[allow(clippy::too_many_arguments)]
fn push_raw_move(
    buf: &mut Vec<RawMove>,
    state: &BeamState,
    dict: &DynamicDict,
    outer: PathStep,
    inner: Option<PathStep>,
    inv_r: f64,
) {
    if outer.out == outer.left || outer.out == outer.right {
        return;
    }
    if state.blocked.contains(&outer.left) || state.blocked.contains(&outer.right) {
        return;
    }
    let mut est = f64::from(state.g) + f64::from(state.span_penalty) + 1.0;
    let leaf_cost = |u: u64| -> f64 {
        if state.needs.contains(&u) {
            0.0
        } else if let Some(cost) = dict.fast_origin_cost(u) {
            f64::from(cost)
        } else {
            (log2_approx(u) * inv_r).max(1.25)
        }
    };
    if let Some(in_step) = inner {
        if in_step.out == in_step.left || in_step.out == in_step.right {
            return;
        }
        if state.blocked.contains(&in_step.left) || state.blocked.contains(&in_step.right) {
            return;
        }
        let other = if outer.left == in_step.out {
            outer.right
        } else {
            outer.left
        };
        est += leaf_cost(other);
        if !state.needs.contains(&in_step.out) && !dict.in_d(in_step.out) {
            est += 1.0 + leaf_cost(in_step.left);
            if in_step.left != in_step.right {
                est += leaf_cost(in_step.right);
            }
        } else {
            est += leaf_cost(in_step.out);
        }
    } else {
        est += leaf_cost(outer.left);
        if outer.left != outer.right {
            est += leaf_cost(outer.right);
        }
    }
    buf.push(RawMove { est, outer, inner });
    if buf.len() >= 128 {
        buf.select_nth_unstable_by(24, |a, b| a.est.total_cmp(&b.est));
        buf.truncate(24);
    }
}

#[inline]
fn log2_approx(v: u64) -> f64 {
    (v.max(1) as f64).log2()
}

fn score_state(state: &BeamState, inv_r: f64) -> f64 {
    let mut h = 0.0f64;
    for &u in &state.needs {
        h += (log2_approx(u) * inv_r).max(1.25);
    }
    f64::from(state.g)
        + f64::from(state.span_penalty)
        + h
        + 0.15 * (state.needs.len().saturating_sub(1) as f64)
}

fn hash_needs(needs: &[u64]) -> u64 {
    let mut h = 0x517C_C1B7_2722_0A95u64 ^ (needs.len() as u64);
    for &u in needs {
        h = splitmix64(h ^ u);
    }
    h
}

fn apply_step_to_state(
    state: &mut BeamState,
    arena: &mut Vec<StepNode>,
    dict: &DynamicDict,
    step: PathStep,
    max_needs: usize,
    max_ops: usize,
    span_weight: f32,
) -> bool {
    if step.out == step.left || step.out == step.right {
        return false;
    }
    if checked_apply(step.op, step.left, step.right, dict.value_limit) != Some(step.out) {
        return false;
    }
    if state.blocked.contains(&step.left) || state.blocked.contains(&step.right) {
        return false;
    }
    if let Some(pos) = state.needs.iter().position(|&v| v == step.out) {
        state.needs.remove(pos);
    } else {
        return false;
    }
    if !state.blocked.contains(&step.out) {
        state.blocked.push(step.out);
    }

    let operands = if step.left == step.right {
        SmallVec::<[u64; 2]>::from_slice(&[step.left])
    } else {
        SmallVec::<[u64; 2]>::from_slice(&[step.left, step.right])
    };
    for u in operands {
        if let Some(cost) = dict.fast_origin_cost(u) {
            if cost == 0 {
                if span_weight > 0.0 && dict.active_v_window.is_none() && dict.active_v.len() > 40 {
                    let last = dict.last_used_step.get(&u).copied().unwrap_or(0);
                    let age = dict.step_clock.saturating_sub(last).min(10);
                    state.span_penalty += span_weight * (age as f32);
                }
                continue;
            }
            if !state.dict_leaves.contains(&u) {
                state.dict_leaves.push(u);
                state.g = state.g.saturating_add(1);
            }
        } else if !state.needs.contains(&u) {
            let idx = state.needs.partition_point(|&x| x > u);
            state.needs.insert(idx, u);
            if state.needs.len() > max_needs {
                return false;
            }
        }
    }

    let idx = arena.len() as u32;
    arena.push(StepNode {
        step,
        parent: state.head,
    });
    state.head = idx;
    state.g = state.g.saturating_add(1);
    usize::from(state.g) < max_ops && state.g <= 40
}

#[allow(clippy::too_many_arguments)]
fn try_expand_step(
    base: &BeamState,
    arena: &mut Vec<StepNode>,
    dict: &DynamicDict,
    step: PathStep,
    family: u8,
    max_needs: usize,
    max_ops: usize,
    inv_r: f64,
    span_weight: f32,
) -> Option<BeamState> {
    let mut next = base.clone();
    next.last_family = family;
    if !apply_step_to_state(
        &mut next,
        arena,
        dict,
        step,
        max_needs,
        max_ops,
        span_weight,
    ) {
        return None;
    }
    next.score = score_state(&next, inv_r);
    Some(next)
}

#[allow(clippy::too_many_arguments)]
fn try_expand_two_steps(
    base: &BeamState,
    arena: &mut Vec<StepNode>,
    dict: &DynamicDict,
    outer: PathStep,
    inner: PathStep,
    family: u8,
    max_needs: usize,
    max_ops: usize,
    inv_r: f64,
    span_weight: f32,
) -> Option<BeamState> {
    let mut next = base.clone();
    next.last_family = family;
    if !apply_step_to_state(
        &mut next,
        arena,
        dict,
        outer,
        max_needs + 1,
        max_ops,
        span_weight,
    ) {
        return None;
    }
    if next.needs.contains(&inner.out)
        && !apply_step_to_state(
            &mut next,
            arena,
            dict,
            inner,
            max_needs,
            max_ops,
            span_weight,
        )
    {
        return None;
    }
    if next.needs.len() > max_needs {
        return None;
    }
    next.score = score_state(&next, inv_r);
    Some(next)
}

#[allow(clippy::too_many_arguments)]
fn try_expand_three_steps(
    base: &BeamState,
    arena: &mut Vec<StepNode>,
    dict: &DynamicDict,
    s_outer: PathStep,
    s_mid: PathStep,
    s_inner: PathStep,
    family: u8,
    max_needs: usize,
    max_ops: usize,
    inv_r: f64,
    span_weight: f32,
) -> Option<BeamState> {
    let mut next = base.clone();
    next.last_family = family;
    if !apply_step_to_state(
        &mut next,
        arena,
        dict,
        s_outer,
        max_needs + 1,
        max_ops,
        span_weight,
    ) {
        return None;
    }
    if next.needs.contains(&s_mid.out)
        && !apply_step_to_state(
            &mut next,
            arena,
            dict,
            s_mid,
            max_needs + 1,
            max_ops,
            span_weight,
        )
    {
        return None;
    }
    if next.needs.contains(&s_inner.out)
        && !apply_step_to_state(
            &mut next,
            arena,
            dict,
            s_inner,
            max_needs,
            max_ops,
            span_weight,
        )
    {
        return None;
    }
    if next.needs.len() > max_needs {
        return None;
    }
    next.score = score_state(&next, inv_r);
    Some(next)
}

struct FactorCache {
    budget: usize,
    cache: HashMap<u64, SmallVec<[(u64, u64); 8]>, U64BuildHasher>,
}

impl FactorCache {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            cache: HashMap::with_capacity_and_hasher(64, U64BuildHasher::default()),
        }
    }

    fn pairs(
        &mut self,
        n: u64,
        dict: &DynamicDict,
        tscratch: &mut TargetScratch,
    ) -> SmallVec<[(u64, u64); 8]> {
        if let Some(cached) = self.cache.get(&n) {
            return cached.clone();
        }
        let mut pairs = SmallVec::new();
        if n >= 16 && self.budget > 0 && !is_prime_u64(n) {
            self.budget -= 1;
            let root = isqrt_u64(n);
            factor_into(n, &mut tscratch.factors, &mut tscratch.factor_scratch);
            enumerate_divisors_into(n, &tscratch.factors, 2, root, 32, &mut tscratch.divisors);
            tscratch.divisors.sort_unstable_by_key(|&d| {
                let in_dict = u8::from(!dict.in_d(d) && !dict.in_d(n / d));
                (in_dict, root.saturating_sub(d))
            });
            for &d in tscratch.divisors.iter().take(8) {
                if d >= 2 && n.is_multiple_of(d) {
                    pairs.push((d, n / d));
                }
            }
        }
        self.cache.insert(n, pairs.clone());
        pairs
    }
}

fn build_path_from_state(
    target: u64,
    state: &BeamState,
    arena: &[StepNode],
    dict: &DynamicDict,
) -> Option<SynthesizedPath> {
    let mut steps = SmallVec::with_capacity(usize::from(state.g));
    for &leaf in &state.dict_leaves {
        if let Some(DictOrigin::E1 { op, a, b }) = dict.origin(leaf) {
            steps.push(PathStep {
                op,
                left: a,
                right: b,
                out: leaf,
            });
        } else if !dict.in_v(leaf) {
            return None;
        }
    }
    let mut cur = state.head;
    while cur != NO_PARENT {
        let node = arena[cur as usize];
        steps.push(node.step);
        cur = node.parent;
    }
    Some(SynthesizedPath { target, steps })
}

struct BeamSearchResult {
    complete: Option<SynthesizedPath>,
    best_partial: Option<(BeamState, Vec<StepNode>)>,
}

fn search_target_beam_best(
    dict: &DynamicDict,
    target: u64,
    cfg: &BeamDictConfig,
    tscratch: &mut TargetScratch,
) -> BeamSearchResult {
    if target == 0 || target > dict.value_limit {
        return BeamSearchResult {
            complete: None,
            best_partial: None,
        };
    }
    if dict.in_v(target) {
        return BeamSearchResult {
            complete: Some(SynthesizedPath {
                target,
                steps: SmallVec::new(),
            }),
            best_partial: None,
        };
    }
    if let Some(DictOrigin::E1 { op, a, b }) = dict.origin(target) {
        return BeamSearchResult {
            complete: Some(SynthesizedPath {
                target,
                steps: SmallVec::from_slice(&[PathStep {
                    op,
                    left: a,
                    right: b,
                    out: target,
                }]),
            }),
            best_partial: None,
        };
    }

    let active_v = dict.active_v();
    let base_rate = cfg.entropy_rate.clamp(6.5, 9.5);
    let eff_r = if active_v.len() < 24 {
        base_rate.min(5.5)
    } else if active_v.len() < 48 {
        base_rate.min(6.8)
    } else {
        base_rate
    };
    let inv_r = 1.0 / eff_r;
    let max_rounds = if target <= 1_024 {
        cfg.max_rounds.min(8)
    } else if active_v.len() < 40 {
        cfg.max_rounds.max(16)
    } else {
        cfg.max_rounds.max(1)
    };
    let beam_width = if target <= 1_024 {
        cfg.beam_width.min(16)
    } else {
        cfg.beam_width.max(4)
    };
    let max_needs = cfg.max_needs.clamp(1, 6);

    let mut arena: Vec<StepNode> = Vec::with_capacity(beam_width * max_rounds * 8);
    let mut initial = BeamState {
        needs: SmallVec::from_slice(&[target]),
        dict_leaves: SmallVec::new(),
        blocked: SmallVec::new(),
        head: NO_PARENT,
        g: 0,
        span_penalty: 0.0,
        score: 0.0,
        last_family: 0,
    };
    initial.score = score_state(&initial, inv_r);

    let mut beam: Vec<BeamState> = vec![initial.clone()];
    let mut best_complete: Option<BeamState> = None;
    let mut best_complete_ops: usize = 41;
    let mut best_partial: BeamState = initial;

    let mut visited_single: HashMap<u64, u16, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(512, U64BuildHasher::default());
    let mut visited_multi: HashMap<u64, u16, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(512, U64BuildHasher::default());
    visited_single.insert(target, 0);

    let mut factor_cache = FactorCache::new(cfg.factor_budget);
    let mut f0_children: Vec<BeamState> = Vec::with_capacity(96);
    let mut f1_children: Vec<BeamState> = Vec::with_capacity(64);
    let mut f2_children: Vec<BeamState> = Vec::with_capacity(64);
    let mut f3_children: Vec<BeamState> = Vec::with_capacity(32);
    let mut f4_children: Vec<BeamState> = Vec::with_capacity(32);
    let mut candidate_children: Vec<CandidateChild> = Vec::with_capacity(beam_width * 24);
    let mut next_beam: Vec<BeamState> = Vec::with_capacity(beam_width);

    let mut raw_buf: Vec<RawMove> = Vec::with_capacity(128);

    let limit = dict.value_limit;
    let d_sorted = dict.d_sorted();

    for round in 0..max_rounds {
        if beam.is_empty() {
            break;
        }
        if let Some(ref best) = best_complete {
            let min_bound = beam
                .iter()
                .map(|s| usize::from(s.g) + s.needs.len())
                .min()
                .unwrap_or(usize::MAX);
            if usize::from(best.g) <= min_bound
                || (round >= 4 && beam.iter().all(|s| best.g <= s.g + 1))
            {
                break;
            }
        }

        candidate_children.clear();

        for (rank_in_beam, state) in beam.iter().enumerate() {
            if state.needs.is_empty() {
                continue;
            }
            let r = state.needs[0];

            f0_children.clear();
            f1_children.clear();
            f2_children.clear();
            f3_children.clear();
            f4_children.clear();

            let push_f = |vec: &mut Vec<BeamState>, st_opt: Option<BeamState>| {
                if let Some(st) = st_opt {
                    vec.push(st);
                }
            };

            // Family 0: Direct 1-op inverses, nearest D sums/diffs, near-squares, and near-cubes.
            if r >= 2 && r.is_multiple_of(2) {
                let half = r / 2;
                push_f(
                    &mut f0_children,
                    try_expand_step(
                        state,
                        &mut arena,
                        dict,
                        PathStep {
                            op: Op::Add,
                            left: half,
                            right: half,
                            out: r,
                        },
                        0,
                        max_needs,
                        best_complete_ops,
                        inv_r,
                        cfg.span_weight,
                    ),
                );
            }
            if !d_sorted.is_empty() {
                let pos = d_sorted.partition_point(|&v| v <= r);
                let lo = pos.saturating_sub(2);
                let hi = (pos + 2).min(d_sorted.len());
                for &x in &d_sorted[lo..hi] {
                    if x < r {
                        push_f(
                            &mut f0_children,
                            try_expand_step(
                                state,
                                &mut arena,
                                dict,
                                PathStep {
                                    op: Op::Add,
                                    left: x,
                                    right: r - x,
                                    out: r,
                                },
                                0,
                                max_needs,
                                best_complete_ops,
                                inv_r,
                                cfg.span_weight,
                            ),
                        );
                    } else if x > r {
                        push_f(
                            &mut f0_children,
                            try_expand_step(
                                state,
                                &mut arena,
                                dict,
                                PathStep {
                                    op: Op::Sub,
                                    left: x,
                                    right: x - r,
                                    out: r,
                                },
                                0,
                                max_needs,
                                best_complete_ops,
                                inv_r,
                                cfg.span_weight,
                            ),
                        );
                    }
                }
            }
            for &v in active_v {
                if v >= 2 && r.is_multiple_of(v) {
                    push_f(
                        &mut f0_children,
                        try_expand_step(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Mul,
                                left: r / v,
                                right: v,
                                out: r,
                            },
                            0,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                }
                if v >= 2 && r <= limit / v {
                    let prod = r * v;
                    if dict.in_d(prod) {
                        push_f(
                            &mut f0_children,
                            try_expand_step(
                                state,
                                &mut arena,
                                dict,
                                PathStep {
                                    op: Op::Div,
                                    left: prod,
                                    right: v,
                                    out: r,
                                },
                                0,
                                max_needs,
                                best_complete_ops,
                                inv_r,
                                cfg.span_weight,
                            ),
                        );
                    }
                }
                if v <= limit - r && dict.in_d(r + v) {
                    push_f(
                        &mut f0_children,
                        try_expand_step(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Sub,
                                left: r + v,
                                right: v,
                                out: r,
                            },
                            0,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                }
                if r > v && dict.in_d(r - v) {
                    push_f(
                        &mut f0_children,
                        try_expand_step(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Add,
                                left: v,
                                right: r - v,
                                out: r,
                            },
                            0,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                }
            }
            for &d in d_sorted.iter().take(64) {
                if r > d && dict.in_d(r - d) {
                    push_f(
                        &mut f0_children,
                        try_expand_step(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Add,
                                left: d,
                                right: r - d,
                                out: r,
                            },
                            0,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                }
                if d <= limit - r && dict.in_d(r + d) {
                    push_f(
                        &mut f0_children,
                        try_expand_step(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Sub,
                                left: r + d,
                                right: d,
                                out: r,
                            },
                            0,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                }
            }

            // Near-square moves.
            let s = isqrt_u64(r);
            if s >= 2 {
                let s2 = s * s;
                if s2 == r {
                    push_f(
                        &mut f0_children,
                        try_expand_step(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Mul,
                                left: s,
                                right: s,
                                out: r,
                            },
                            0,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                } else {
                    let rem = r - s2;
                    if dict.fast_in_d_small(rem) || rem <= (1 << 18) {
                        push_f(
                            &mut f0_children,
                            try_expand_two_steps(
                                state,
                                &mut arena,
                                dict,
                                PathStep {
                                    op: Op::Add,
                                    left: s2,
                                    right: rem,
                                    out: r,
                                },
                                PathStep {
                                    op: Op::Mul,
                                    left: s,
                                    right: s,
                                    out: s2,
                                },
                                0,
                                max_needs,
                                best_complete_ops,
                                inv_r,
                                cfg.span_weight,
                            ),
                        );
                    }
                    if let Some(sp1) = s.checked_add(1)
                        && let Some(sp1_2) = sp1.checked_mul(sp1)
                        && sp1_2 <= limit
                        && sp1_2 > r
                    {
                        let diff = sp1_2 - r;
                        if dict.fast_in_d_small(diff) || diff <= (1 << 18) {
                            push_f(
                                &mut f0_children,
                                try_expand_two_steps(
                                    state,
                                    &mut arena,
                                    dict,
                                    PathStep {
                                        op: Op::Sub,
                                        left: sp1_2,
                                        right: diff,
                                        out: r,
                                    },
                                    PathStep {
                                        op: Op::Mul,
                                        left: sp1,
                                        right: sp1,
                                        out: sp1_2,
                                    },
                                    0,
                                    max_needs,
                                    best_complete_ops,
                                    inv_r,
                                    cfg.span_weight,
                                ),
                            );
                        }
                    }
                }
                if !d_sorted.is_empty() {
                    let sp = d_sorted.partition_point(|&v| v <= s);
                    for idx in [sp.saturating_sub(1), sp] {
                        if idx < d_sorted.len() {
                            let x = d_sorted[idx];
                            if x >= 2
                                && u128::from(x) * u128::from(x) <= u128::from(limit)
                                && x * x != r
                            {
                                let x2 = x * x;
                                let delta = r.abs_diff(x2);
                                if delta < r / 2 || dict.fast_in_d_small(delta) {
                                    let outer = if x2 < r {
                                        PathStep {
                                            op: Op::Add,
                                            left: x2,
                                            right: delta,
                                            out: r,
                                        }
                                    } else {
                                        PathStep {
                                            op: Op::Sub,
                                            left: x2,
                                            right: delta,
                                            out: r,
                                        }
                                    };
                                    push_f(
                                        &mut f0_children,
                                        try_expand_two_steps(
                                            state,
                                            &mut arena,
                                            dict,
                                            outer,
                                            PathStep {
                                                op: Op::Mul,
                                                left: x,
                                                right: x,
                                                out: x2,
                                            },
                                            0,
                                            max_needs,
                                            best_complete_ops,
                                            inv_r,
                                            cfg.span_weight,
                                        ),
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // Exact / near-cube moves via icbrt_u64.
            let c3_root = icbrt_u64(r);
            if c3_root >= 2 {
                let c2 = c3_root * c3_root;
                let c3 = c2 * c3_root;
                if c3 == r {
                    push_f(
                        &mut f0_children,
                        try_expand_two_steps(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Mul,
                                left: c2,
                                right: c3_root,
                                out: r,
                            },
                            PathStep {
                                op: Op::Mul,
                                left: c3_root,
                                right: c3_root,
                                out: c2,
                            },
                            0,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                } else {
                    let rem = r - c3;
                    if dict.fast_in_d_small(rem) || rem <= (1 << 16) {
                        push_f(
                            &mut f0_children,
                            try_expand_three_steps(
                                state,
                                &mut arena,
                                dict,
                                PathStep {
                                    op: Op::Add,
                                    left: c3,
                                    right: rem,
                                    out: r,
                                },
                                PathStep {
                                    op: Op::Mul,
                                    left: c2,
                                    right: c3_root,
                                    out: c3,
                                },
                                PathStep {
                                    op: Op::Mul,
                                    left: c3_root,
                                    right: c3_root,
                                    out: c2,
                                },
                                0,
                                max_needs,
                                best_complete_ops,
                                inv_r,
                                cfg.span_weight,
                            ),
                        );
                    }
                }
                if let Some(cp1) = c3_root.checked_add(1)
                    && let Some(cp2) = cp1.checked_mul(cp1)
                    && let Some(cp3) = cp2.checked_mul(cp1)
                    && cp3 <= limit
                    && cp3 > r
                {
                    let diff = cp3 - r;
                    if dict.fast_in_d_small(diff) || diff <= (1 << 16) {
                        push_f(
                            &mut f0_children,
                            try_expand_three_steps(
                                state,
                                &mut arena,
                                dict,
                                PathStep {
                                    op: Op::Sub,
                                    left: cp3,
                                    right: diff,
                                    out: r,
                                },
                                PathStep {
                                    op: Op::Mul,
                                    left: cp2,
                                    right: cp1,
                                    out: cp3,
                                },
                                PathStep {
                                    op: Op::Mul,
                                    left: cp1,
                                    right: cp1,
                                    out: cp2,
                                },
                                0,
                                max_needs,
                                best_complete_ops,
                                inv_r,
                                cfg.span_weight,
                            ),
                        );
                    }
                }
            }

            // Family 1: Quotient-remainder splits r = q * m +- rem over v_mul_probes and e1_mod_scan.
            raw_buf.clear();
            for &m in &dict.v_mul_probes {
                if m < 2 || m > r {
                    continue;
                }
                let q0 = r / m;
                for q in [q0.saturating_sub(1), q0, q0.saturating_add(1)] {
                    if q < 2 || q == r || u128::from(q) * u128::from(m) > u128::from(limit) {
                        continue;
                    }
                    let prod = q * m;
                    let rem = r.abs_diff(prod);
                    if rem == 0 {
                        continue;
                    }
                    if dict.fast_in_d_small(rem)
                        || dict.in_d(q)
                        || (rem <= 256 && m >= 16 && state.needs.len() == 1)
                    {
                        let outer = if prod < r {
                            PathStep {
                                op: Op::Add,
                                left: prod,
                                right: rem,
                                out: r,
                            }
                        } else {
                            PathStep {
                                op: Op::Sub,
                                left: prod,
                                right: rem,
                                out: r,
                            }
                        };
                        push_raw_move(
                            &mut raw_buf,
                            state,
                            dict,
                            outer,
                            Some(PathStep {
                                op: Op::Mul,
                                left: q,
                                right: m,
                                out: prod,
                            }),
                            inv_r,
                        );
                    }
                }
            }

            let mod_limit = if round < 4 && rank_in_beam < 20 {
                2_048
            } else if round < 4 {
                1_024
            } else {
                512
            };
            let end_idx = dict.e1_mod_scan.partition_point(|&m| m <= r / 2);
            let start_idx = end_idx.saturating_sub(mod_limit);
            for &m in &dict.e1_mod_scan[start_idx..end_idx] {
                let q0 = r / m;
                let rem0 = r - q0 * m;
                if rem0 == 0 {
                    push_raw_move(
                        &mut raw_buf,
                        state,
                        dict,
                        PathStep {
                            op: Op::Mul,
                            left: q0,
                            right: m,
                            out: r,
                        },
                        None,
                        inv_r,
                    );
                    continue;
                }
                if q0 >= 2 && dict.fast_origin_cost(rem0).is_some() {
                    let prod = q0 * m;
                    push_raw_move(
                        &mut raw_buf,
                        state,
                        dict,
                        PathStep {
                            op: Op::Add,
                            left: prod,
                            right: rem0,
                            out: r,
                        },
                        Some(PathStep {
                            op: Op::Mul,
                            left: q0,
                            right: m,
                            out: prod,
                        }),
                        inv_r,
                    );
                }
                let rem1 = m - rem0;
                if let Some(q1) = q0.checked_add(1)
                    && u128::from(q1) * u128::from(m) <= u128::from(limit)
                    && dict.fast_origin_cost(rem1).is_some()
                {
                    let prod1 = q1 * m;
                    push_raw_move(
                        &mut raw_buf,
                        state,
                        dict,
                        PathStep {
                            op: Op::Sub,
                            left: prod1,
                            right: rem1,
                            out: r,
                        },
                        Some(PathStep {
                            op: Op::Mul,
                            left: q1,
                            right: m,
                            out: prod1,
                        }),
                        inv_r,
                    );
                }
                if q0 >= 2
                    && m <= SMALL_BITSET_LIMIT
                    && rem0 <= SMALL_BITSET_LIMIT.saturating_sub(m)
                    && dict.fast_origin_cost(m + rem0).is_some()
                {
                    let prod_m1 = (q0 - 1) * m;
                    push_raw_move(
                        &mut raw_buf,
                        state,
                        dict,
                        PathStep {
                            op: Op::Add,
                            left: prod_m1,
                            right: m + rem0,
                            out: r,
                        },
                        Some(PathStep {
                            op: Op::Mul,
                            left: q0 - 1,
                            right: m,
                            out: prod_m1,
                        }),
                        inv_r,
                    );
                }
            }

            // Reverse-division neighbor match: r * m == d_neighbor +- delta.
            if !d_sorted.is_empty() {
                let max_m = limit / r;
                for &m in &dict.v_mul_probes {
                    if m > max_m {
                        break;
                    }
                    let x = r * m;
                    let pos = d_sorted.partition_point(|&v| v <= x);
                    for idx in [pos.saturating_sub(1), pos] {
                        if idx < d_sorted.len() {
                            let q = d_sorted[idx];
                            let delta = q.abs_diff(x);
                            if delta > 0 && dict.fast_origin_cost(delta).is_some() {
                                let inner = if q < x {
                                    PathStep {
                                        op: Op::Add,
                                        left: q,
                                        right: delta,
                                        out: x,
                                    }
                                } else {
                                    PathStep {
                                        op: Op::Sub,
                                        left: q,
                                        right: delta,
                                        out: x,
                                    }
                                };
                                push_raw_move(
                                    &mut raw_buf,
                                    state,
                                    dict,
                                    PathStep {
                                        op: Op::Div,
                                        left: x,
                                        right: m,
                                        out: r,
                                    },
                                    Some(inner),
                                    inv_r,
                                );
                            }
                        }
                    }
                }
            }

            if raw_buf.len() > 24 {
                raw_buf.select_nth_unstable_by(24, |a, b| a.est.total_cmp(&b.est));
                raw_buf.truncate(24);
            }
            for mv in &raw_buf {
                let st_opt = match mv.inner {
                    Some(inner) => try_expand_two_steps(
                        state,
                        &mut arena,
                        dict,
                        mv.outer,
                        inner,
                        1,
                        max_needs,
                        best_complete_ops,
                        inv_r,
                        cfg.span_weight,
                    ),
                    None => try_expand_step(
                        state,
                        &mut arena,
                        dict,
                        mv.outer,
                        1,
                        max_needs,
                        best_complete_ops,
                        inv_r,
                        cfg.span_weight,
                    ),
                };
                push_f(&mut f1_children, st_opt);
            }

            let use_full_sweep = if d_sorted.len() <= 24_000 {
                round < 4 && rank_in_beam < 20
            } else {
                round < 3 && rank_in_beam < 8
            };

            // Family 2: Sorted-D nearest-product approximations minimizing |r - X * p|.
            raw_buf.clear();
            if use_full_sweep {
                sweep_two_ptr_mul(dict, state, r, limit, inv_r, &mut raw_buf);
            } else if !d_sorted.is_empty() {
                for &x in &dict.v_mul_probes {
                    let q = r / x;
                    if q < 2 {
                        continue;
                    }
                    let pos = d_sorted.partition_point(|&v| v <= q);
                    for idx in [pos.saturating_sub(1), pos] {
                        if idx >= d_sorted.len() {
                            continue;
                        }
                        let p = d_sorted[idx];
                        if p < 2 || u128::from(x) * u128::from(p) > u128::from(limit) {
                            continue;
                        }
                        let prod = x * p;
                        if prod == r {
                            push_raw_move(
                                &mut raw_buf,
                                state,
                                dict,
                                PathStep {
                                    op: Op::Mul,
                                    left: x,
                                    right: p,
                                    out: r,
                                },
                                None,
                                inv_r,
                            );
                            continue;
                        }
                        let delta = r.abs_diff(prod);
                        if dict.fast_origin_cost(delta).is_some() || delta < r - (r >> 2) {
                            let outer = if prod < r {
                                PathStep {
                                    op: Op::Add,
                                    left: prod,
                                    right: delta,
                                    out: r,
                                }
                            } else {
                                PathStep {
                                    op: Op::Sub,
                                    left: prod,
                                    right: delta,
                                    out: r,
                                }
                            };
                            push_raw_move(
                                &mut raw_buf,
                                state,
                                dict,
                                outer,
                                Some(PathStep {
                                    op: Op::Mul,
                                    left: x,
                                    right: p,
                                    out: prod,
                                }),
                                inv_r,
                            );
                        }
                    }
                }
            }
            if raw_buf.len() > 24 {
                raw_buf.select_nth_unstable_by(24, |a, b| a.est.total_cmp(&b.est));
                raw_buf.truncate(24);
            }
            for mv in &raw_buf {
                let st_opt = match mv.inner {
                    Some(inner) => try_expand_two_steps(
                        state,
                        &mut arena,
                        dict,
                        mv.outer,
                        inner,
                        2,
                        max_needs,
                        best_complete_ops,
                        inv_r,
                        cfg.span_weight,
                    ),
                    None => try_expand_step(
                        state,
                        &mut arena,
                        dict,
                        mv.outer,
                        2,
                        max_needs,
                        best_complete_ops,
                        inv_r,
                        cfg.span_weight,
                    ),
                };
                push_f(&mut f2_children, st_opt);
            }

            // Family 4: Nearest sum/difference approximations |r - (v +- p)| and |r - (p - v)|.
            raw_buf.clear();
            if use_full_sweep {
                sweep_two_ptr_add(dict, state, r, limit, inv_r, &mut raw_buf);
                sweep_two_ptr_sub(dict, state, r, inv_r, &mut raw_buf);
            } else if !d_sorted.is_empty() {
                let unit_slice: &[u64] = if dict.in_v(1) { &[1] } else { &[] };
                for &v in unit_slice.iter().chain(dict.v_mul_probes.iter()) {
                    // v + p near r
                    if r > v {
                        let target_p = r - v;
                        let pos = d_sorted.partition_point(|&x| x <= target_p);
                        for idx in [pos.saturating_sub(1), pos] {
                            if idx >= d_sorted.len() {
                                continue;
                            }
                            let p = d_sorted[idx];
                            if u128::from(v) + u128::from(p) > u128::from(limit) {
                                continue;
                            }
                            let sum = v + p;
                            let delta = r.abs_diff(sum);
                            if delta == 0 {
                                push_raw_move(
                                    &mut raw_buf,
                                    state,
                                    dict,
                                    PathStep {
                                        op: Op::Add,
                                        left: v,
                                        right: p,
                                        out: r,
                                    },
                                    None,
                                    inv_r,
                                );
                            } else if dict.fast_origin_cost(delta).is_some() || delta < r - (r >> 3)
                            {
                                let outer = if sum < r {
                                    PathStep {
                                        op: Op::Add,
                                        left: sum,
                                        right: delta,
                                        out: r,
                                    }
                                } else {
                                    PathStep {
                                        op: Op::Sub,
                                        left: sum,
                                        right: delta,
                                        out: r,
                                    }
                                };
                                push_raw_move(
                                    &mut raw_buf,
                                    state,
                                    dict,
                                    outer,
                                    Some(PathStep {
                                        op: Op::Add,
                                        left: v,
                                        right: p,
                                        out: sum,
                                    }),
                                    inv_r,
                                );
                            }
                        }
                    }

                    // p - v near r
                    if r <= limit - v {
                        let target_p = r + v;
                        let pos = d_sorted.partition_point(|&x| x <= target_p);
                        for idx in [pos.saturating_sub(1), pos] {
                            if idx >= d_sorted.len() {
                                continue;
                            }
                            let p = d_sorted[idx];
                            if p <= v {
                                continue;
                            }
                            let diff = p - v;
                            let delta = r.abs_diff(diff);
                            if delta == 0 {
                                push_raw_move(
                                    &mut raw_buf,
                                    state,
                                    dict,
                                    PathStep {
                                        op: Op::Sub,
                                        left: p,
                                        right: v,
                                        out: r,
                                    },
                                    None,
                                    inv_r,
                                );
                            } else if dict.fast_origin_cost(delta).is_some() || delta < r - (r >> 3)
                            {
                                let outer = if diff < r {
                                    PathStep {
                                        op: Op::Add,
                                        left: diff,
                                        right: delta,
                                        out: r,
                                    }
                                } else {
                                    PathStep {
                                        op: Op::Sub,
                                        left: diff,
                                        right: delta,
                                        out: r,
                                    }
                                };
                                push_raw_move(
                                    &mut raw_buf,
                                    state,
                                    dict,
                                    outer,
                                    Some(PathStep {
                                        op: Op::Sub,
                                        left: p,
                                        right: v,
                                        out: diff,
                                    }),
                                    inv_r,
                                );
                            }
                        }
                    }

                    // v - p near r
                    if v > r {
                        let target_p = v - r;
                        let pos = d_sorted.partition_point(|&x| x <= target_p);
                        for idx in [pos.saturating_sub(1), pos] {
                            if idx >= d_sorted.len() {
                                continue;
                            }
                            let p = d_sorted[idx];
                            if p >= v {
                                continue;
                            }
                            let diff = v - p;
                            let delta = r.abs_diff(diff);
                            if delta == 0 {
                                push_raw_move(
                                    &mut raw_buf,
                                    state,
                                    dict,
                                    PathStep {
                                        op: Op::Sub,
                                        left: v,
                                        right: p,
                                        out: r,
                                    },
                                    None,
                                    inv_r,
                                );
                            } else if dict.fast_origin_cost(delta).is_some() || delta < r - (r >> 3)
                            {
                                let outer = if diff < r {
                                    PathStep {
                                        op: Op::Add,
                                        left: diff,
                                        right: delta,
                                        out: r,
                                    }
                                } else {
                                    PathStep {
                                        op: Op::Sub,
                                        left: diff,
                                        right: delta,
                                        out: r,
                                    }
                                };
                                push_raw_move(
                                    &mut raw_buf,
                                    state,
                                    dict,
                                    outer,
                                    Some(PathStep {
                                        op: Op::Sub,
                                        left: v,
                                        right: p,
                                        out: diff,
                                    }),
                                    inv_r,
                                );
                            }
                        }
                    }
                }
            }
            if raw_buf.len() > 24 {
                raw_buf.select_nth_unstable_by(24, |a, b| a.est.total_cmp(&b.est));
                raw_buf.truncate(24);
            }
            for mv in &raw_buf {
                let st_opt = match mv.inner {
                    Some(inner) => try_expand_two_steps(
                        state,
                        &mut arena,
                        dict,
                        mv.outer,
                        inner,
                        4,
                        max_needs,
                        best_complete_ops,
                        inv_r,
                        cfg.span_weight,
                    ),
                    None => try_expand_step(
                        state,
                        &mut arena,
                        dict,
                        mv.outer,
                        4,
                        max_needs,
                        best_complete_ops,
                        inv_r,
                        cfg.span_weight,
                    ),
                };
                push_f(&mut f4_children, st_opt);
            }

            // Family 3: Pollard-Rho divisor tails on r and r +- c.
            if r >= 16 {
                let pairs = factor_cache.pairs(r, dict, tscratch);
                for (a, b) in pairs {
                    push_f(
                        &mut f3_children,
                        try_expand_step(
                            state,
                            &mut arena,
                            dict,
                            PathStep {
                                op: Op::Mul,
                                left: a,
                                right: b,
                                out: r,
                            },
                            3,
                            max_needs,
                            best_complete_ops,
                            inv_r,
                            cfg.span_weight,
                        ),
                    );
                }

                if round <= 2 && rank_in_beam < 4 && r >= (1 << 16) {
                    let mut offsets: SmallVec<[u64; 6]> = SmallVec::new();
                    for fixed in [1u64, 2u64] {
                        if dict.in_d(fixed) && fixed < r && !offsets.contains(&fixed) {
                            offsets.push(fixed);
                        }
                    }
                    for &v in active_v {
                        if offsets.len() >= 6 {
                            break;
                        }
                        if v < r && v <= (1 << 20) && !offsets.contains(&v) {
                            offsets.push(v);
                        }
                    }
                    for c in offsets {
                        if r > c + 4 {
                            let m = r - c;
                            let mp = factor_cache.pairs(m, dict, tscratch);
                            let mut non_d_kept = 0usize;
                            for (a, b) in mp {
                                let has_d = dict.in_d(a) || dict.in_d(b);
                                if !has_d {
                                    if !(state.needs.len() == 1 && m >= (1 << 24) && non_d_kept < 2)
                                    {
                                        continue;
                                    }
                                    non_d_kept += 1;
                                }
                                push_f(
                                    &mut f3_children,
                                    try_expand_two_steps(
                                        state,
                                        &mut arena,
                                        dict,
                                        PathStep {
                                            op: Op::Add,
                                            left: m,
                                            right: c,
                                            out: r,
                                        },
                                        PathStep {
                                            op: Op::Mul,
                                            left: a,
                                            right: b,
                                            out: m,
                                        },
                                        3,
                                        max_needs,
                                        best_complete_ops,
                                        inv_r,
                                        cfg.span_weight,
                                    ),
                                );
                            }
                        }
                        if c <= limit - r {
                            let m = r + c;
                            let mp = factor_cache.pairs(m, dict, tscratch);
                            let mut non_d_kept = 0usize;
                            for (a, b) in mp {
                                let has_d = dict.in_d(a) || dict.in_d(b);
                                if !has_d {
                                    if !(state.needs.len() == 1 && m >= (1 << 24) && non_d_kept < 2)
                                    {
                                        continue;
                                    }
                                    non_d_kept += 1;
                                }
                                push_f(
                                    &mut f3_children,
                                    try_expand_two_steps(
                                        state,
                                        &mut arena,
                                        dict,
                                        PathStep {
                                            op: Op::Sub,
                                            left: m,
                                            right: c,
                                            out: r,
                                        },
                                        PathStep {
                                            op: Op::Mul,
                                            left: a,
                                            right: b,
                                            out: m,
                                        },
                                        3,
                                        max_needs,
                                        best_complete_ops,
                                        inv_r,
                                        cfg.span_weight,
                                    ),
                                );
                            }
                        }
                    }
                }
            }

            let mut absorb = |mut vec: Vec<BeamState>, cap: usize| {
                vec.sort_unstable_by(|lhs, rhs| {
                    lhs.score
                        .total_cmp(&rhs.score)
                        .then_with(|| lhs.g.cmp(&rhs.g))
                        .then_with(|| lhs.needs.len().cmp(&rhs.needs.len()))
                });
                let mut pushed = 0usize;
                for child in vec {
                    if child.needs.is_empty() {
                        if usize::from(child.g) < best_complete_ops {
                            best_complete_ops = usize::from(child.g);
                            best_complete = Some(child);
                        }
                        continue;
                    }
                    if child.score < best_partial.score {
                        best_partial = child.clone();
                    }
                    let nh = hash_needs(&child.needs);
                    let improved = if child.needs.len() == 1 {
                        let key = child.needs[0];
                        match visited_single.get_mut(&key) {
                            Some(prev) if child.g >= *prev => false,
                            Some(prev) => {
                                *prev = child.g;
                                true
                            }
                            None => {
                                visited_single.insert(key, child.g);
                                true
                            }
                        }
                    } else {
                        match visited_multi.get_mut(&nh) {
                            Some(prev) if child.g >= *prev => false,
                            Some(prev) => {
                                *prev = child.g;
                                true
                            }
                            None => {
                                visited_multi.insert(nh, child.g);
                                true
                            }
                        }
                    };
                    if improved {
                        candidate_children.push(CandidateChild {
                            state: child,
                            needs_hash: nh,
                        });
                        pushed += 1;
                        if pushed >= cap {
                            break;
                        }
                    }
                }
            };

            absorb(core::mem::take(&mut f0_children), 16);
            absorb(core::mem::take(&mut f1_children), 16);
            absorb(core::mem::take(&mut f2_children), 16);
            absorb(core::mem::take(&mut f3_children), 12);
            absorb(core::mem::take(&mut f4_children), 16);
        }

        if candidate_children.is_empty() {
            break;
        }

        candidate_children.sort_unstable_by(|lhs, rhs| {
            lhs.state
                .score
                .total_cmp(&rhs.state.score)
                .then_with(|| lhs.state.g.cmp(&rhs.state.g))
                .then_with(|| lhs.state.needs.len().cmp(&rhs.state.needs.len()))
        });

        next_beam.clear();
        let mut chosen_hashes: HashSet<u64, U64BuildHasher> =
            HashSet::with_capacity_and_hasher(beam_width * 2, U64BuildHasher::default());
        let reserve_per_fam = (beam_width / 8).max(2);
        let mut fam_counts = [0usize; 5];

        // Reserve top slots for each active move family before pure greedy fill.
        for cand in &candidate_children {
            let fam = usize::from(cand.state.last_family.min(4));
            if fam_counts[fam] < reserve_per_fam
                && next_beam.len() < beam_width
                && usize::from(cand.state.g) < best_complete_ops
                && chosen_hashes.insert(cand.needs_hash)
            {
                fam_counts[fam] += 1;
                next_beam.push(cand.state.clone());
            }
        }
        for cand in candidate_children.drain(..) {
            if next_beam.len() >= beam_width {
                break;
            }
            if usize::from(cand.state.g) < best_complete_ops
                && chosen_hashes.insert(cand.needs_hash)
            {
                next_beam.push(cand.state);
            }
        }

        core::mem::swap(&mut beam, &mut next_beam);
    }

    let complete = best_complete
        .as_ref()
        .and_then(|st| build_path_from_state(target, st, &arena, dict));
    let best_partial_out = if complete.is_none() && best_partial.head != NO_PARENT {
        Some((best_partial, arena))
    } else {
        None
    };

    BeamSearchResult {
        complete,
        best_partial: best_partial_out,
    }
}

/// Runs backward beam-dictionary search for a single `target` against `dict`.
#[must_use]
pub fn search_target_beam(
    dict: &DynamicDict,
    target: u64,
    cfg: &BeamDictConfig,
    tscratch: &mut TargetScratch,
) -> Option<SynthesizedPath> {
    search_target_beam_best(dict, target, cfg, tscratch).complete
}

fn order_targets(
    targets: &[u64],
    order: TargetOrder,
    profile: Option<&PuzzleProfile>,
    seed: u64,
) -> Vec<u64> {
    let mut ordered: Vec<u64> = targets.to_vec();
    ordered.sort_unstable();
    ordered.dedup();
    match order {
        TargetOrder::Ascending => {}
        TargetOrder::Descending => ordered.reverse(),
        TargetOrder::ProfileOrdered => {
            if let Some(prof) = profile {
                let mut included: HashSet<u64, U64BuildHasher> =
                    HashSet::with_capacity_and_hasher(ordered.len() * 2, U64BuildHasher::default());
                let allowed: HashSet<u64, U64BuildHasher> = ordered.iter().copied().collect();
                let mut clustered = Vec::with_capacity(ordered.len());
                for kind in [
                    ClusterKind::Multiplicative,
                    ClusterKind::Shared,
                    ClusterKind::Tiny,
                    ClusterKind::Independent,
                ] {
                    for cluster in &prof.clusters {
                        if cluster.kind != kind {
                            continue;
                        }
                        let mut ctargets = cluster.targets.clone();
                        ctargets.sort_unstable();
                        for t in ctargets {
                            if allowed.contains(&t) && included.insert(t) {
                                clustered.push(t);
                            }
                        }
                    }
                }
                for t in ordered {
                    if included.insert(t) {
                        clustered.push(t);
                    }
                }
                return clustered;
            }
        }
        TargetOrder::SeededShuffle => {
            let mut rng = SplitMixRng::new(seed);
            rng.shuffle(&mut ordered);
        }
    }
    ordered
}

fn seed_warm_ladder(builder: &mut DagBuilder<'_>) {
    if !builder.ensure_unit() {
        return;
    }
    let limit = builder.puzzle.value_limit;
    let s_max = builder.pool.iter().copied().max().unwrap_or(1);
    let _ = builder.try_apply(Op::Add, 1, 1); // 2
    let _ = builder.try_apply(Op::Add, 2, 1); // 3
    let _ = builder.try_apply(Op::Mul, 2, 2); // 4
    let _ = builder.try_apply(Op::Add, 4, 1); // 5
    let _ = builder.try_apply(Op::Mul, 4, 4); // 16
    let _ = builder.try_apply(Op::Mul, 16, 16); // 256
    let _ = builder.try_apply(Op::Mul, 256, 256); // 65_536
    if s_max > 1 && s_max <= limit / s_max {
        let _ = builder.try_apply(Op::Mul, s_max, s_max);
    }
    if builder.contains(256) && s_max <= limit / 256 {
        let _ = builder.try_apply(Op::Mul, s_max, 256);
    }
}

fn commit_partial_state(
    builder: &mut DagBuilder<'_>,
    dict: &DynamicDict,
    target: u64,
    partial: &BeamState,
    arena: &[StepNode],
    used_buf: &mut Vec<u64>,
) -> bool {
    let mut trial = builder.clone();
    for &leaf in &partial.dict_leaves {
        if let Some(DictOrigin::E1 { op, a, b }) = dict.origin(leaf) {
            let _ = trial.try_apply(op, a, b);
            used_buf.push(a);
            used_buf.push(b);
        }
    }
    let mut needs_sorted = partial.needs.clone();
    needs_sorted.sort_unstable();
    for &u in &needs_sorted {
        if !trial.synthesize_value_safe(u, 0) {
            return false;
        }
    }
    let mut chain: SmallVec<[PathStep; 24]> = SmallVec::new();
    let mut cur = partial.head;
    while cur != NO_PARENT {
        let node = arena[cur as usize];
        chain.push(node.step);
        cur = node.parent;
    }
    for &step in &chain {
        if !trial.contains(step.out) && !trial.apply_step(step) {
            return false;
        }
        used_buf.push(step.left);
        used_buf.push(step.right);
    }
    if !trial.contains(target) {
        return false;
    }

    let mut fallback = builder.clone();
    if fallback.synthesize_value_safe(target, 0) && fallback.op_count() <= trial.op_count() {
        *builder = fallback;
    } else {
        *builder = trial;
    }
    true
}

fn materialize_dict_val(
    builder: &mut DagBuilder<'_>,
    dict: &DynamicDict,
    val: u64,
    used_buf: &mut Vec<u64>,
) -> bool {
    if builder.contains(val) {
        return true;
    }
    if let Some(DictOrigin::E1 { op, a, b }) = dict.origin(val)
        && builder.try_apply(op, a, b) == Some(val)
    {
        used_buf.push(a);
        used_buf.push(b);
        return true;
    }
    false
}

fn find_exact_two_op_hit(dict: &DynamicDict, target: u64, limit: u64) -> Option<(Op, u64, u64)> {
    let unit_slice: &[u64] = if dict.in_v(1) { &[1] } else { &[] };
    for &v in unit_slice.iter().chain(dict.v_mul_probes.iter()) {
        if target > v && dict.fast_origin_cost(target - v).is_some() {
            return Some((Op::Add, target - v, v));
        }
        if v <= limit - target && dict.fast_origin_cost(target + v).is_some() {
            return Some((Op::Sub, target + v, v));
        }
        if v >= 2 && target.is_multiple_of(v) && dict.fast_origin_cost(target / v).is_some() {
            return Some((Op::Mul, target / v, v));
        }
        if v >= 2 && target <= limit / v && dict.fast_origin_cost(target * v).is_some() {
            return Some((Op::Div, target * v, v));
        }
    }
    None
}

fn drain_trivial_targets(
    remaining: &mut Vec<u64>,
    builder: &mut DagBuilder<'_>,
    dict: &mut DynamicDict,
    used_buf: &mut Vec<u64>,
) {
    let limit = builder.puzzle.value_limit;
    loop {
        if builder.op_count() >= MAX_INSTRUCTIONS {
            break;
        }
        used_buf.clear();
        let mut drained = false;

        remaining.retain(|&t| {
            if builder.contains(t) {
                used_buf.push(t);
                false
            } else {
                true
            }
        });

        let mut next_rem: Vec<u64> = Vec::with_capacity(remaining.len());
        let old = core::mem::take(remaining);
        for t in old {
            if let Some(DictOrigin::E1 { op, a, b }) = dict.origin(t)
                && builder.try_apply(op, a, b) == Some(t)
            {
                used_buf.push(a);
                used_buf.push(b);
                drained = true;
            } else {
                next_rem.push(t);
            }
        }
        *remaining = next_rem;

        if !drained && builder.op_count() + 2 <= MAX_INSTRUCTIONS {
            let mut after_two: Vec<u64> = Vec::with_capacity(remaining.len());
            let old2 = core::mem::take(remaining);
            for t in old2 {
                if !drained
                    && let Some((outer_op, d_val, v)) = find_exact_two_op_hit(dict, t, limit)
                    && materialize_dict_val(builder, dict, d_val, used_buf)
                    && builder.try_apply(outer_op, d_val, v) == Some(t)
                {
                    used_buf.push(v);
                    used_buf.push(d_val);
                    drained = true;
                } else {
                    after_two.push(t);
                }
            }
            *remaining = after_two;
        }

        if !drained {
            break;
        }
        dict.sync_from_builder(builder, used_buf, remaining);
    }
}

#[inline]
fn bit_len_u64(v: u64) -> usize {
    (64 - v.leading_zeros()) as usize
}

/// Extracts up to 8 high-utility middle-layer pre-seed hubs from pairwise `>= 10`-bit GCDs,
/// shared smooth prime-power / composite factors, and multi-anchor LLL / shifted-target hidden bases.
#[must_use]
pub fn extract_preseed_hubs(puzzle: &Puzzle, profile: &PuzzleProfile) -> Vec<u64> {
    let vl = puzzle.value_limit;
    let req = &profile.required_targets;
    if req.is_empty() || vl < 2 {
        return Vec::new();
    }

    let starts_set: HashSet<u64, U64BuildHasher> = puzzle.starting_values.iter().copied().collect();
    let targets_set: HashSet<u64, U64BuildHasher> = req.iter().copied().collect();
    let mut scores: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(64, U64BuildHasher::default());

    let bump = |map: &mut HashMap<u64, usize, U64BuildHasher>, val: u64, score: usize| {
        if val >= 2 && val <= vl && !starts_set.contains(&val) {
            let entry = map.entry(val).or_insert(0);
            if score > *entry {
                *entry = score;
            }
        }
    };

    // 1. Pairwise >= 10-bit target GCDs (excluding exact targets and starting values).
    let mut gcd_cands: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(32, U64BuildHasher::default());
    for i in 0..req.len() {
        for j in (i + 1)..req.len() {
            let g = gcd_u64(req[i], req[j]);
            if g >= 1_024 && g <= vl && !starts_set.contains(&g) && !targets_set.contains(&g) {
                gcd_cands.insert(g);
            }
        }
    }
    for g in gcd_cands {
        let div_cnt = req.iter().filter(|&&t| t.is_multiple_of(g)).count();
        if div_cnt >= 2 {
            bump(&mut scores, g, div_cnt * bit_len_u64(g) * 2);
        }
    }

    // 2. Shared smooth prime powers (5 <= p <= 100_000, p^k <= 1e9) and small composites.
    let mut pp_counts: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(64, U64BuildHasher::default());
    let mut comp_counts: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(64, U64BuildHasher::default());
    for diag in &profile.target_diags {
        let mut seen_pp: SmallVec<[u64; 16]> = SmallVec::new();
        let mut small_primes: SmallVec<[u64; 8]> = SmallVec::new();
        for &(p, exp) in &diag.factors {
            if (5..=100_000).contains(&p) {
                small_primes.push(p);
                let mut cur = 1u64;
                for _ in 0..exp {
                    let Some(next) = cur.checked_mul(p) else {
                        break;
                    };
                    if next > 1_000_000_000 || next > vl {
                        break;
                    }
                    cur = next;
                    if cur >= 5 && !seen_pp.contains(&cur) {
                        seen_pp.push(cur);
                        *pp_counts.entry(cur).or_insert(0) += 1;
                    }
                }
            }
        }
        let lim = small_primes.len().min(6);
        let mut seen_comp: SmallVec<[u64; 16]> = SmallVec::new();
        for a in 0..lim {
            for b in (a + 1)..lim {
                if let Some(prod) = small_primes[a].checked_mul(small_primes[b])
                    && prod <= 1_000_000_000
                    && prod <= vl
                    && !seen_comp.contains(&prod)
                {
                    seen_comp.push(prod);
                    *comp_counts.entry(prod).or_insert(0) += 1;
                }
            }
        }
    }
    for (val, cnt) in pp_counts {
        if cnt >= 2 && !targets_set.contains(&val) {
            bump(&mut scores, val, cnt * bit_len_u64(val));
        }
    }
    for (val, cnt) in comp_counts {
        if cnt >= 3 && !targets_set.contains(&val) {
            bump(&mut scores, val, cnt * bit_len_u64(val));
        }
    }

    // 3. Multi-anchor LLL hidden bases, nearby difference GCDs, and shifted-target GCDs.
    let count_inliers = |lb: &slpebble_num::LatentBaseMatch| -> usize {
        let tol = u128::from((lb.base / 1_000).clamp(16, (lb.base / 8).max(16)));
        lb.multipliers
            .iter()
            .zip(&lb.remainders)
            .filter(|&(&m, &r)| m >= 1 && r.unsigned_abs() <= tol)
            .count()
            .max(2)
    };
    if let Some(ref lb) = profile.latent_base
        && lb.base >= 16
    {
        bump(
            &mut scores,
            lb.base,
            count_inliers(lb) * bit_len_u64(lb.base) * 3,
        );
    }
    if let Some(dh) = profile.diff_gcd_hub
        && dh >= 16
    {
        bump(&mut scores, dh, bit_len_u64(dh) * 6);
    }
    if profile.latent_base.is_none() && req.len() >= 4 {
        let start = req.len().saturating_sub(12);
        if let Some(lb) = find_simultaneous_diophantine_base(&req[start..], 1_000_000)
            && lb.base >= 16
        {
            bump(
                &mut scores,
                lb.base,
                count_inliers(&lb) * bit_len_u64(lb.base) * 3,
            );
        }
    }

    let mut diffs: Vec<u64> = Vec::with_capacity(64);
    for i in 0..req.len() {
        for j in (i + 1)..req.len().min(i + 4) {
            let d = req[j].abs_diff(req[i]);
            if d >= 1_024 {
                diffs.push(d);
            }
            if diffs.len() >= 64 {
                break;
            }
        }
        if diffs.len() >= 64 {
            break;
        }
    }
    let mut diff_gcds: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(32, U64BuildHasher::default());
    for i in 0..diffs.len() {
        for j in (i + 1)..diffs.len() {
            let g = gcd_u64(diffs[i], diffs[j]);
            if g >= 1_024 && g <= vl && !starts_set.contains(&g) && !targets_set.contains(&g) {
                *diff_gcds.entry(g).or_insert(0) += 1;
            }
        }
    }
    for (g, cnt) in diff_gcds {
        bump(&mut scores, g, (cnt + 1) * bit_len_u64(g) * 2);
    }

    let mut shifted_gcds: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(32, U64BuildHasher::default());
    for &s in puzzle.starting_values.iter().take(4) {
        if s == 0 {
            continue;
        }
        let mut shifted: SmallVec<[u64; 32]> = SmallVec::new();
        for &t in req.iter().take(16) {
            if let Some(sp) = t.checked_add(s)
                && sp <= vl
            {
                shifted.push(sp);
            }
            if t > s {
                shifted.push(t - s);
            }
        }
        for i in 0..shifted.len() {
            for j in (i + 1)..shifted.len() {
                let g = gcd_u64(shifted[i], shifted[j]);
                if g >= 1_024 && g <= vl && !starts_set.contains(&g) && !targets_set.contains(&g) {
                    *shifted_gcds.entry(g).or_insert(0) += 1;
                }
            }
        }
    }
    for (g, cnt) in shifted_gcds {
        if cnt >= 2 {
            bump(&mut scores, g, cnt * bit_len_u64(g));
        }
    }

    let mut ranked: Vec<(usize, u64)> = scores.into_iter().map(|(v, sc)| (sc, v)).collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    ranked.truncate(8);
    ranked.into_iter().map(|(_, v)| v).collect()
}

fn seed_preseed_hubs(
    builder: &mut DagBuilder<'_>,
    hubs: &[u64],
    max_hubs: usize,
    tscratch: &mut TargetScratch,
) {
    if hubs.is_empty() || max_hubs == 0 {
        return;
    }
    let mut dict = DynamicDict::from_builder(builder, None, 24_576, 512);
    let cfg = BeamDictConfig {
        beam_width: 24,
        max_rounds: 8,
        factor_budget: 8,
        max_e1: 24_576,
        max_mod_scan: 512,
        ..BeamDictConfig::default()
    };
    let mut used_buf = Vec::with_capacity(16);
    let mut seeded = 0usize;
    for &hub in hubs {
        if seeded >= max_hubs {
            break;
        }
        if hub < 2 || hub > builder.puzzle.value_limit || builder.contains(hub) {
            continue;
        }
        if let Some(path) = search_target_beam(&dict, hub, &cfg, tscratch)
            && path.steps.len() <= 10
            && builder.op_count() + path.steps.len() < MAX_INSTRUCTIONS
            && builder.apply_path(&path)
        {
            used_buf.clear();
            for &s in &path.steps {
                used_buf.push(s.left);
                used_buf.push(s.right);
            }
            dict.sync_from_builder(builder, &used_buf, &[]);
            seeded += 1;
        }
    }
}

/// Synthesizes `targets` into `builder` using [`DynamicDict`] and backward beam search,
/// usable standalone or chained onto an existing Phase 1 structured backbone.
pub fn solve_beam_dict_into(
    targets: &[u64],
    builder: &mut DagBuilder<'_>,
    profile: Option<&PuzzleProfile>,
    cfg: &BeamDictConfig,
    tscratch: &mut TargetScratch,
) -> bool {
    let ordered = order_targets(targets, cfg.target_order, profile, cfg.seed);
    if ordered.is_empty() {
        return true;
    }

    let max_t = ordered.iter().copied().max().unwrap_or(0);
    if cfg.warm_seed && builder.pool.len() < 8 && ordered.len() >= 6 && max_t > (1 << 20) {
        seed_warm_ladder(builder);
    }
    if !cfg.preseed_hubs.is_empty() {
        seed_preseed_hubs(builder, &cfg.preseed_hubs, cfg.preseed_hubs.len(), tscratch);
    }

    let mut remaining = ordered.clone();
    let mut dict =
        DynamicDict::from_builder(builder, cfg.active_v_window, cfg.max_e1, cfg.max_mod_scan);
    let mut used_buf: Vec<u64> = Vec::with_capacity(32);

    while !remaining.is_empty() {
        drain_trivial_targets(&mut remaining, builder, &mut dict, &mut used_buf);
        if remaining.is_empty() {
            break;
        }
        if builder.op_count() >= MAX_INSTRUCTIONS {
            return false;
        }

        if builder.pool.len() < 32
            && remaining.len() >= 4
            && cfg.target_order != TargetOrder::SeededShuffle
        {
            let probe_n = remaining.len().min(8);
            let probe_cfg = BeamDictConfig {
                beam_width: 8,
                max_rounds: 4,
                factor_budget: 4,
                preseed_hubs: SmallVec::new(),
                ..cfg.clone()
            };
            let mut best_idx = 0usize;
            let mut best_key = (u16::MAX, f64::INFINITY);
            for (idx, &cand_t) in remaining[..probe_n].iter().enumerate() {
                let probe = search_target_beam_best(&dict, cand_t, &probe_cfg, tscratch);
                let key = if let Some(ref p) = probe.complete {
                    (p.steps.len() as u16, p.steps.len() as f64)
                } else if let Some((ref st, _)) = probe.best_partial {
                    (u16::MAX, st.score)
                } else {
                    (u16::MAX, f64::INFINITY)
                };
                if key.0 < best_key.0 || (key.0 == best_key.0 && key.1 < best_key.1) {
                    best_key = key;
                    best_idx = idx;
                }
            }
            if best_idx != 0 {
                remaining.swap(0, best_idx);
            }
        }

        let target = remaining.remove(0);
        if builder.contains(target) {
            used_buf.clear();
            used_buf.push(target);
            dict.sync_from_builder(builder, &used_buf, &remaining);
            continue;
        }

        used_buf.clear();
        let res = search_target_beam_best(&dict, target, cfg, tscratch);
        let mut ok = false;
        if let Some(ref path) = res.complete
            && builder.apply_path(path)
        {
            for &step in &path.steps {
                used_buf.push(step.left);
                used_buf.push(step.right);
            }
            ok = true;
        } else if let Some((ref partial, ref arena)) = res.best_partial
            && commit_partial_state(builder, &dict, target, partial, arena, &mut used_buf)
        {
            ok = true;
        }

        if !ok && !builder.synthesize_value_safe(target, 0) {
            return false;
        }
        dict.sync_from_builder(builder, &used_buf, &remaining);
    }

    ordered.iter().all(|&t| builder.contains(t))
}

fn run_beam_dict_variant(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    cfg: &BeamDictConfig,
    tscratch: &mut TargetScratch,
) -> Option<CandidateDag> {
    let mut builder = DagBuilder::new(puzzle);
    if !solve_beam_dict_into(
        &profile.required_targets,
        &mut builder,
        Some(profile),
        cfg,
        tscratch,
    ) {
        return None;
    }
    builder.finalize(cfg.tag)
}

/// Runs the Backward Beam-Dictionary portfolio (both full-`V` and register-windowed modes,
/// plus seeded diversity restarts) and returns all feasible 48-register candidates.
#[must_use]
pub fn solve_beam_dict_portfolio(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    seed: u64,
    beam_restarts: usize,
    tscratch: &mut TargetScratch,
) -> Vec<CandidateDag> {
    if profile.required_targets.is_empty() {
        return Vec::new();
    }

    let full_configs = [
        BeamDictConfig {
            beam_width: 64,
            max_rounds: 12,
            entropy_rate: 8.0,
            active_v_window: None,
            target_order: TargetOrder::Ascending,
            warm_seed: false,
            span_weight: 0.01,
            factor_budget: 24,
            tag: "beam_dict_full_asc_r8",
            ..BeamDictConfig::default()
        },
        BeamDictConfig {
            beam_width: 64,
            max_rounds: 12,
            entropy_rate: 7.5,
            active_v_window: None,
            target_order: TargetOrder::Ascending,
            warm_seed: true,
            span_weight: 0.0,
            factor_budget: 24,
            tag: "beam_dict_full_asc_warm_r75",
            ..BeamDictConfig::default()
        },
        BeamDictConfig {
            beam_width: 32,
            max_rounds: 12,
            entropy_rate: 8.5,
            active_v_window: None,
            target_order: TargetOrder::Descending,
            warm_seed: true,
            span_weight: 0.01,
            factor_budget: 12,
            tag: "beam_dict_full_desc_r85",
            ..BeamDictConfig::default()
        },
    ];

    let mut candidates = Vec::new();
    let mut full_feasible = false;
    for cfg in &full_configs {
        if let Some(cand) = run_beam_dict_variant(puzzle, profile, cfg, tscratch) {
            full_feasible = true;
            candidates.push(cand);
        }
    }

    if full_feasible {
        if candidates.len() < 2 {
            let win54_cfg = BeamDictConfig {
                beam_width: 32,
                max_rounds: 12,
                entropy_rate: 8.0,
                active_v_window: Some(54),
                target_order: TargetOrder::Ascending,
                warm_seed: true,
                factor_budget: 12,
                tag: "beam_dict_win54_asc_r8",
                ..BeamDictConfig::default()
            };
            if let Some(cand) = run_beam_dict_variant(puzzle, profile, &win54_cfg, tscratch) {
                candidates.push(cand);
            }
        }
    } else {
        let windows = [
            (112usize, "beam_dict_win112_asc_r8"),
            (92usize, "beam_dict_win92_asc_r8"),
            (76usize, "beam_dict_win76_asc_r8"),
            (64usize, "beam_dict_win64_asc_r8"),
            (54usize, "beam_dict_win54_asc_r8"),
            (46usize, "beam_dict_win46_asc_r8"),
            (40usize, "beam_dict_win40_asc_r8"),
        ];
        let mut prof_tried = false;
        for &(win, tag) in &windows {
            let wcfg = BeamDictConfig {
                beam_width: 48,
                max_rounds: 12,
                entropy_rate: 8.0,
                active_v_window: Some(win),
                target_order: TargetOrder::Ascending,
                warm_seed: true,
                factor_budget: 16,
                tag,
                ..BeamDictConfig::default()
            };
            if let Some(cand) = run_beam_dict_variant(puzzle, profile, &wcfg, tscratch) {
                candidates.push(cand);
                if !prof_tried {
                    prof_tried = true;
                    let prof_cfg = BeamDictConfig {
                        beam_width: 48,
                        max_rounds: 12,
                        entropy_rate: 7.5,
                        active_v_window: Some(win),
                        target_order: TargetOrder::ProfileOrdered,
                        warm_seed: true,
                        factor_budget: 16,
                        tag: "beam_dict_win_prof_r75",
                        ..BeamDictConfig::default()
                    };
                    if let Some(pcand) = run_beam_dict_variant(puzzle, profile, &prof_cfg, tscratch)
                    {
                        candidates.push(pcand);
                    }
                }
                if candidates.len() >= 2 {
                    break;
                }
            }
        }
    }

    let preseed_all = extract_preseed_hubs(puzzle, profile);
    if !preseed_all.is_empty() {
        let mut preseed_hubs: SmallVec<[u64; 4]> = SmallVec::new();
        preseed_hubs.extend_from_slice(&preseed_all[..preseed_all.len().min(3)]);
        let pcfg = BeamDictConfig {
            beam_width: 48,
            max_rounds: 12,
            entropy_rate: 8.0,
            active_v_window: if full_feasible { None } else { Some(64) },
            target_order: TargetOrder::Ascending,
            warm_seed: true,
            factor_budget: 16,
            preseed_hubs,
            tag: "beam_dict_preseed",
            ..BeamDictConfig::default()
        };
        if let Some(cand) = run_beam_dict_variant(puzzle, profile, &pcfg, tscratch) {
            candidates.push(cand);
        }
    }

    let rates = [6.5f64, 7.2, 8.0, 8.8, 9.5];
    let restart_wins = [None, Some(64), Some(48)];
    if beam_restarts > 1 {
        for r_idx in 1..beam_restarts {
            let rseed = splitmix64(seed ^ (r_idx as u64) ^ 0x9E37_79B9_7F4A_7C15);
            let rcfg = BeamDictConfig {
                beam_width: 48,
                max_rounds: 12,
                entropy_rate: rates[r_idx % rates.len()],
                active_v_window: restart_wins[r_idx % restart_wins.len()],
                target_order: TargetOrder::SeededShuffle,
                warm_seed: !r_idx.is_multiple_of(2),
                seed: rseed,
                tag: "beam_dict_restart",
                ..BeamDictConfig::default()
            };
            if let Some(cand) = run_beam_dict_variant(puzzle, profile, &rcfg, tscratch) {
                candidates.push(cand);
            }
        }
    } else if seed != 0 {
        let seeded_cfg = BeamDictConfig {
            beam_width: 32,
            max_rounds: 12,
            entropy_rate: 8.0,
            active_v_window: None,
            target_order: TargetOrder::SeededShuffle,
            warm_seed: true,
            factor_budget: 12,
            seed,
            tag: "beam_dict_seeded",
            ..BeamDictConfig::default()
        };
        if let Some(cand) = run_beam_dict_variant(puzzle, profile, &seeded_cfg, tscratch) {
            candidates.push(cand);
        }
    }

    candidates
}

/// Generates a single randomized diverse Backward Beam-Dictionary lineage varying target order,
/// beam width (`64..=max_beam_width`), entropy rate (`6.5..=9.5`), working-set window, and
/// 1 to 3 GCD/smooth/LLL or mid-scale structural hubs.
#[must_use]
pub fn generate_diverse_lineage(
    puzzle: &Puzzle,
    profile: &PuzzleProfile,
    cfg: &DiverseLineageConfig,
    tscratch: &mut TargetScratch,
) -> Option<CandidateDag> {
    const WIDTHS: [usize; 5] = [64, 96, 128, 160, 192];
    const WINDOWS: [Option<usize>; 6] = [None, Some(96), Some(76), Some(64), Some(52), Some(44)];
    if profile.required_targets.is_empty() {
        return None;
    }
    let mut rng = SplitMixRng::new(cfg.seed);

    let ord_roll = rng.next_u64() % 100;
    let target_order = if ord_roll < 60 {
        TargetOrder::SeededShuffle
    } else if ord_roll < 75 {
        TargetOrder::Descending
    } else if ord_roll < 90 {
        TargetOrder::ProfileOrdered
    } else {
        TargetOrder::Ascending
    };

    let width_cap = cfg.max_beam_width.max(64);
    let beam_width = WIDTHS[(rng.next_u64() as usize) % WIDTHS.len()].min(width_cap);

    let unit = (rng.next_u64() as f64) / (u64::MAX as f64);
    let entropy_rate = 6.5 + 3.0 * unit;

    let active_v_window = WINDOWS[(rng.next_u64() as usize) % WINDOWS.len()];

    let target_hub_cnt = 1 + ((rng.next_u64() as usize) % 3);
    let mut hub_pool: Vec<u64> = if cfg.allow_preseed {
        extract_preseed_hubs(puzzle, profile)
    } else {
        Vec::new()
    };

    let req = &profile.required_targets;
    let starts_set: HashSet<u64, U64BuildHasher> = puzzle.starting_values.iter().copied().collect();
    let mut mid_cands: Vec<u64> = Vec::with_capacity(32);
    for &t in req.iter().take(16) {
        for cand in [isqrt_u64(t), icbrt_u64(t)] {
            let bl = bit_len_u64(cand);
            if (12..=36).contains(&bl) && cand <= puzzle.value_limit && !starts_set.contains(&cand)
            {
                mid_cands.push(cand);
            }
        }
        let m = 2 + (rng.next_u64() % 15);
        let q = t / m;
        let qbl = bit_len_u64(q);
        if (12..=36).contains(&qbl) && q <= puzzle.value_limit && !starts_set.contains(&q) {
            mid_cands.push(q);
        }
    }
    if req.len() >= 2 {
        for _ in 0..8 {
            let i = (rng.next_u64() as usize) % req.len();
            let j = (rng.next_u64() as usize) % req.len();
            if i != j {
                let d = req[i].abs_diff(req[j]);
                let bl = bit_len_u64(d);
                if (12..=36).contains(&bl) && d <= puzzle.value_limit && !starts_set.contains(&d) {
                    mid_cands.push(d);
                }
            }
        }
    }
    mid_cands.sort_unstable();
    mid_cands.dedup();
    rng.shuffle(&mut mid_cands);

    let mut preseed_hubs: SmallVec<[u64; 4]> = SmallVec::new();
    for h in hub_pool.drain(..) {
        if preseed_hubs.len() >= target_hub_cnt {
            break;
        }
        if !preseed_hubs.contains(&h) {
            preseed_hubs.push(h);
        }
    }
    for h in mid_cands {
        if preseed_hubs.len() >= target_hub_cnt {
            break;
        }
        if !preseed_hubs.contains(&h) {
            preseed_hubs.push(h);
        }
    }

    let warm_seed = (rng.next_u64() & 1) == 0;
    let shuffle_seed = rng.next_u64();
    let bcfg = BeamDictConfig {
        beam_width,
        max_rounds: 12,
        entropy_rate,
        active_v_window,
        target_order,
        warm_seed,
        factor_budget: 16,
        seed: shuffle_seed,
        preseed_hubs,
        tag: cfg.tag,
        ..BeamDictConfig::default()
    };
    if let Some(cand) = run_beam_dict_variant(puzzle, profile, &bcfg, tscratch) {
        return Some(cand);
    }
    if active_v_window.is_none() {
        let retry = BeamDictConfig {
            active_v_window: Some(54),
            ..bcfg
        };
        return run_beam_dict_variant(puzzle, profile, &retry, tscratch);
    }
    None
}
