//! Elite Diversity Archive governed by Jaccard novelty and exclusive per-target cone dominance.

use std::sync::Arc;

use hashbrown::HashMap;
use slpebble_core::{CandidateDag, NodeKind, Puzzle, ValueDag};
use slpebble_mitm_cpu::U64BuildHasher;

/// Default maximum archive population when none is specified (`60..=150`).
pub const DEFAULT_ARCHIVE_CAPACITY: usize = 80;
/// Default Jaccard novelty admission ceiling (`max_jaccard < 0.75`).
pub const DEFAULT_JACCARD_THRESHOLD: f64 = 0.75;

/// Single archived candidate with cached value set and per-target cone costs.
#[derive(Clone, Debug)]
pub struct EliteEntry {
    /// Verified candidate DAG and 48-register program.
    pub cand: CandidateDag,
    /// Instruction count (`cand.program.len()`).
    pub op_count: usize,
    /// Exact peak live registers required.
    pub peak_regs: u8,
    /// Sum of computed node bit-lengths.
    pub bit_sum: u64,
    /// Sorted deduplicated set of computed `Op` values for O(N) Jaccard evaluation.
    pub sorted_vals: Vec<u64>,
    /// Transitive ancestor op count per index in `puzzle.required_targets()`.
    pub cone_costs: Vec<u16>,
    entry_id: u64,
}

/// Immutable read-only archive snapshot safely shareable across parallel workers.
#[derive(Clone, Debug)]
pub struct ArchiveSnapshot {
    /// Current archive members ordered best-first by `(op_count, peak_regs, bit_sum)`.
    pub entries: Vec<EliteEntry>,
    /// Index of the incumbent global best candidate in `entries` (always `0` when non-empty).
    pub best_idx: usize,
    /// Monotonically incremented whenever the archive admits or evicts a member.
    pub generation: u64,
}

impl ArchiveSnapshot {
    /// Returns the incumbent global best candidate in this snapshot.
    #[must_use]
    pub fn best(&self) -> Option<&CandidateDag> {
        self.entries.get(self.best_idx).map(|e| &e.cand)
    }

    /// Selects up to `limit` diverse candidates emphasizing global quality and target-cone complementarity.
    #[must_use]
    pub fn diverse_subset(&self, limit: usize) -> Vec<CandidateDag> {
        if self.entries.is_empty() || limit == 0 {
            return Vec::new();
        }
        let target_cap = limit.min(self.entries.len());
        let mut chosen = Vec::with_capacity(target_cap);
        let mut picked = vec![false; self.entries.len()];

        chosen.push(self.best_idx);
        picked[self.best_idx] = true;

        let n_targets = self.entries[0].cone_costs.len();
        for ti in 0..n_targets {
            if chosen.len() >= target_cap {
                break;
            }
            if let Some((best_ti_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(idx, _)| !picked[*idx])
                .min_by_key(|(_, e)| (e.cone_costs[ti], e.op_count, e.peak_regs))
            {
                let cur_best_cone = chosen
                    .iter()
                    .map(|&idx| self.entries[idx].cone_costs[ti])
                    .min()
                    .unwrap_or(u16::MAX);
                if self.entries[best_ti_idx].cone_costs[ti] < cur_best_cone {
                    picked[best_ti_idx] = true;
                    chosen.push(best_ti_idx);
                }
            }
        }

        while chosen.len() < target_cap {
            let mut next_idx = None;
            let mut best_key = (f64::MAX, usize::MAX, u8::MAX);
            for (idx, entry) in self.entries.iter().enumerate() {
                if picked[idx] {
                    continue;
                }
                let max_jacc = chosen
                    .iter()
                    .map(|&c_idx| {
                        sorted_value_jaccard(&entry.sorted_vals, &self.entries[c_idx].sorted_vals)
                    })
                    .fold(0.0_f64, f64::max);
                let bucket_jacc = (max_jacc * 20.0).round() / 20.0;
                if (bucket_jacc, entry.op_count, entry.peak_regs) < best_key {
                    best_key = (bucket_jacc, entry.op_count, entry.peak_regs);
                    next_idx = Some(idx);
                }
            }
            let Some(idx) = next_idx else {
                break;
            };
            picked[idx] = true;
            chosen.push(idx);
        }

        chosen
            .into_iter()
            .map(|idx| self.entries[idx].cand.clone())
            .collect()
    }
}

/// Bounded diversity-preserving elite archive with per-target exclusive cone protection.
#[derive(Clone, Debug)]
pub struct EliteArchive {
    req_targets: Vec<u64>,
    capacity: usize,
    jaccard_threshold: f64,
    entries: Vec<EliteEntry>,
    generation: u64,
    next_entry_id: u64,
}

impl EliteArchive {
    /// Initializes an empty `EliteArchive` bounded by `capacity` and `jaccard_threshold`.
    #[must_use]
    pub fn new(puzzle: &Puzzle, capacity: usize, jaccard_threshold: f64) -> Self {
        let req_targets = puzzle.required_targets();
        Self {
            req_targets,
            capacity: capacity.clamp(4, 256),
            jaccard_threshold: jaccard_threshold.clamp(0.1, 0.99),
            entries: Vec::new(),
            generation: 0,
            next_entry_id: 1,
        }
    }

    /// Initializes an `EliteArchive` with standard defaults (`capacity = 80`, `jaccard < 0.75`).
    #[must_use]
    pub fn with_defaults(puzzle: &Puzzle) -> Self {
        Self::new(puzzle, DEFAULT_ARCHIVE_CAPACITY, DEFAULT_JACCARD_THRESHOLD)
    }

    /// Current member count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Current mutation generation counter.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Returns all entries sorted best-first.
    #[must_use]
    pub fn entries(&self) -> &[EliteEntry] {
        &self.entries
    }

    /// Returns the global incumbent best candidate.
    #[must_use]
    pub fn best(&self) -> Option<&CandidateDag> {
        self.entries.first().map(|e| &e.cand)
    }

    /// Emits an immutable `Arc<ArchiveSnapshot>` isolated from subsequent archive updates.
    #[must_use]
    pub fn snapshot(&self) -> Arc<ArchiveSnapshot> {
        Arc::new(ArchiveSnapshot {
            entries: self.entries.clone(),
            best_idx: 0,
            generation: self.generation,
        })
    }

    /// Inserts `cand` if distinct by `edge_hash` and either novel (`Jaccard < threshold`),
    /// archive below capacity, global-best improving, or strictly improving any target cone.
    pub fn insert(&mut self, cand: CandidateDag) -> bool {
        let eh = cand.dag.edge_hash;
        if self
            .entries
            .iter()
            .any(|e| e.cand.dag.edge_hash == eh && e.op_count == cand.program.len())
        {
            return false;
        }

        let op_count = cand.program.len();
        let peak_regs = cand.peak_regs;
        let bit_sum = cand.dag.bit_sum();
        let sorted_vals = sorted_distinct_op_values(&cand.dag);
        let cone_costs = compute_cone_costs(&self.req_targets, &cand.dag);

        let new_score = (op_count, peak_regs, bit_sum);
        let improves_best = self
            .entries
            .first()
            .is_none_or(|b| new_score < (b.op_count, b.peak_regs, b.bit_sum));

        let improves_cone = self.entries.is_empty()
            || (0..self.req_targets.len()).any(|ti| {
                let cur_min = self
                    .entries
                    .iter()
                    .map(|e| e.cone_costs[ti])
                    .min()
                    .unwrap_or(u16::MAX);
                cone_costs[ti] < cur_min
            });

        let max_jaccard = self
            .entries
            .iter()
            .map(|e| sorted_value_jaccard(&sorted_vals, &e.sorted_vals))
            .fold(0.0_f64, f64::max);

        if self.entries.len() >= self.capacity {
            let best_ops = self.entries[0].op_count;
            let jaccard_ceil = best_ops + best_ops.div_ceil(4) + 8;
            let cone_ceil = best_ops + best_ops.div_ceil(2) + 8;
            let allow_by_cone = improves_cone && op_count <= cone_ceil;
            let allow_by_jacc = max_jaccard < self.jaccard_threshold && op_count <= jaccard_ceil;
            if !improves_best && !allow_by_cone && !allow_by_jacc {
                return false;
            }
        }

        let new_id = self.next_entry_id;
        self.next_entry_id += 1;
        self.entries.push(EliteEntry {
            cand,
            op_count,
            peak_regs,
            bit_sum,
            sorted_vals,
            cone_costs,
            entry_id: new_id,
        });

        self.entries
            .sort_by_key(|e| (e.op_count, e.peak_regs, e.bit_sum, e.cand.dag.edge_hash));

        if self.entries.len() > self.capacity && self.evict_one() == Some(new_id) {
            return false;
        }
        self.generation += 1;
        true
    }

    fn evict_one(&mut self) -> Option<u64> {
        if self.entries.len() <= 1 {
            return None;
        }
        let n = self.entries.len();
        let mut protected = vec![false; n];
        protected[0] = true;
        let mut protected_cnt = 1usize;
        let best_ops = self.entries[0].op_count;
        let immunity_ceil = best_ops + (best_ops * 7).div_ceil(20) + 8;
        let max_protected = self.capacity.saturating_sub(1).max(1);

        for ti in 0..self.req_targets.len() {
            let min_c = self
                .entries
                .iter()
                .map(|e| e.cone_costs[ti])
                .min()
                .unwrap_or(u16::MAX);
            let mut champs = Vec::new();
            for (idx, e) in self.entries.iter().enumerate() {
                if e.cone_costs[ti] == min_c {
                    champs.push(idx);
                }
            }
            if champs.len() == 1
                && !protected[champs[0]]
                && self.entries[champs[0]].op_count <= immunity_ceil
                && protected_cnt < max_protected
            {
                protected[champs[0]] = true;
                protected_cnt += 1;
            }
        }

        let mut victim = None;
        let mut worst_key = (0usize, 0u8, 0u32, 0u64);
        for pass_protected in [false, true] {
            for idx in 1..n {
                if !pass_protected && protected[idx] {
                    continue;
                }
                let e = &self.entries[idx];
                let sim_to_better = self.entries[..idx]
                    .iter()
                    .map(|b| sorted_value_jaccard(&e.sorted_vals, &b.sorted_vals))
                    .fold(0.0_f64, f64::max);
                let sim_q = ((sim_to_better.clamp(0.0, 1.0) * 1000.0) as i32).cast_unsigned();
                let key = (e.op_count, e.peak_regs, sim_q, e.bit_sum);
                if victim.is_none() || key > worst_key {
                    worst_key = key;
                    victim = Some(idx);
                }
            }
            if victim.is_some() {
                break;
            }
        }

        victim.map(|idx| self.entries.remove(idx).entry_id)
    }
}

/// Computes exact sorted distinct non-root computed values in `dag`.
#[must_use]
pub fn sorted_distinct_op_values(dag: &ValueDag) -> Vec<u64> {
    let mut vals: Vec<u64> = dag
        .nodes
        .iter()
        .filter_map(|n| matches!(n.kind, NodeKind::Op { .. }).then_some(n.val))
        .collect();
    vals.sort_unstable();
    vals.dedup();
    vals
}

/// Exact Jaccard similarity of two sorted deduplicated `u64` value slices in O(|A| + |B|) time.
#[must_use]
pub fn sorted_value_jaccard(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut ia = 0usize;
    let mut ib = 0usize;
    let mut inter = 0usize;
    while ia < a.len() && ib < b.len() {
        match a[ia].cmp(&b[ib]) {
            std::cmp::Ordering::Less => ia += 1,
            std::cmp::Ordering::Greater => ib += 1,
            std::cmp::Ordering::Equal => {
                inter += 1;
                ia += 1;
                ib += 1;
            }
        }
    }
    let union = a.len() + b.len() - inter;
    if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    }
}

/// Computes exact op-ancestor cone sizes for every value in `req_targets`.
#[must_use]
pub fn compute_cone_costs(req_targets: &[u64], dag: &ValueDag) -> Vec<u16> {
    if req_targets.is_empty() {
        return Vec::new();
    }
    if dag.nodes.is_empty() {
        return vec![u16::MAX; req_targets.len()];
    }
    let n = dag.nodes.len();
    let words = n.div_ceil(64);
    let mut op_bitsets = vec![0u64; n * words];
    let mut op_counts = vec![0usize; n];
    let mut best_by_val: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(n, U64BuildHasher::default());

    for i in 0..n {
        let base = i * words;
        if let NodeKind::Op { left, right, .. } = dag.nodes[i].kind {
            op_bitsets[base + (i >> 6)] |= 1u64 << (i & 63);
            let l_base = left.index() * words;
            let r_base = right.index() * words;
            for w in 0..words {
                op_bitsets[base + w] |= op_bitsets[l_base + w] | op_bitsets[r_base + w];
            }
        }
        let ones: u32 = op_bitsets[base..base + words]
            .iter()
            .map(|w| w.count_ones())
            .sum();
        op_counts[i] = ones as usize;

        let val = dag.nodes[i].val;
        best_by_val
            .entry(val)
            .and_modify(|prev| {
                if op_counts[i] < op_counts[*prev] {
                    *prev = i;
                }
            })
            .or_insert(i);
    }

    req_targets
        .iter()
        .map(|t| {
            best_by_val.get(t).map_or(u16::MAX, |&idx| {
                u16::try_from(op_counts[idx]).unwrap_or(u16::MAX)
            })
        })
        .collect()
}
