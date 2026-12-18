//! Exact CPU reference `AffineScanner` using `Reciprocal60`, blocked Bloom filtering, and `checked_apply`.

use hashbrown::HashSet;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{AffineFilter, AffineHit, AffineScanner, U64BuildHasher};

use crate::bloom::{BlockedBloomFilter, DEFAULT_BITS_PER_KEY};
use crate::reciprocal::{MAX_DIVISOR_60, Reciprocal60};

/// CPU reference implementation of 60-bit reciprocal affine scanning (`t = u * v +- w`).
#[derive(Clone, Copy, Debug)]
pub struct CpuAffineScanner {
    /// Bloom filter bits allocated per `f2_values` entry (`DEFAULT_BITS_PER_KEY = 28`).
    pub bits_per_key: usize,
    /// Enable the blocked Bloom pre-filter ahead of exact hash-set membership lookup.
    pub use_bloom: bool,
}

impl Default for CpuAffineScanner {
    fn default() -> Self {
        Self {
            bits_per_key: DEFAULT_BITS_PER_KEY,
            use_bloom: true,
        }
    }
}

impl CpuAffineScanner {
    /// Constructs a `CpuAffineScanner` with explicit Bloom configuration.
    #[must_use]
    pub const fn new(bits_per_key: usize, use_bloom: bool) -> Self {
        Self {
            bits_per_key,
            use_bloom,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_affine_impl(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
        filter: Option<&AffineFilter<'_>>,
    ) -> Vec<AffineHit> {
        if max_hits == 0
            || value_limit == 0
            || u_candidates.is_empty()
            || f2_values.is_empty()
            || targets.is_empty()
        {
            return Vec::new();
        }

        let max_legal = value_limit.min(MAX_DIVISOR_60);
        let mut exact_f2: HashSet<u64, U64BuildHasher> =
            HashSet::with_capacity_and_hasher(f2_values.len(), U64BuildHasher::default());
        let mut clean_f2 = Vec::with_capacity(f2_values.len());
        for &v in f2_values {
            if v >= 1 && v <= value_limit && exact_f2.insert(v) {
                clean_f2.push(v);
            }
        }
        if clean_f2.is_empty() {
            return Vec::new();
        }

        let mut recs = Vec::with_capacity(u_candidates.len());
        let mut seen_u: HashSet<u64, U64BuildHasher> =
            HashSet::with_capacity_and_hasher(u_candidates.len(), U64BuildHasher::default());
        for &u in u_candidates {
            if u >= 1
                && u <= max_legal
                && seen_u.insert(u)
                && let Some(rec) = Reciprocal60::new(u)
            {
                recs.push(rec);
            }
        }
        if recs.is_empty() {
            return Vec::new();
        }

        let valid_target_count = targets
            .iter()
            .filter(|&&t| t >= 1 && t <= max_legal)
            .count();
        if valid_target_count == 0 {
            return Vec::new();
        }

        // Skip Bloom construction on tiny scans where hash lookups are cheaper than building.
        let bloom = if self.use_bloom && recs.len().saturating_mul(valid_target_count) >= 4_096 {
            Some(BlockedBloomFilter::build(&clean_f2, self.bits_per_key))
        } else {
            None
        };

        let w_set: Option<HashSet<u64, U64BuildHasher>> =
            filter.and_then(|f| f.w_allowed).and_then(|slice| {
                if slice.len() > 16 {
                    let mut set =
                        HashSet::with_capacity_and_hasher(slice.len(), U64BuildHasher::default());
                    set.extend(slice.iter().copied());
                    Some(set)
                } else {
                    None
                }
            });
        let max_w_bits = filter.and_then(|f| f.max_w_bits);
        let small_w_slice = if w_set.is_none() {
            filter.and_then(|f| f.w_allowed)
        } else {
            None
        };

        let w_matches = |w_val: u64, exact_div: bool| -> bool {
            if exact_div || w_val == 0 {
                return true;
            }
            if let Some(max_bits) = max_w_bits
                && 64 - w_val.leading_zeros() > u32::from(max_bits)
            {
                return false;
            }
            if let Some(ref set) = w_set {
                return set.contains(&w_val);
            }
            if let Some(slice) = small_w_slice {
                return slice.contains(&w_val);
            }
            true
        };

        let mut hits = Vec::with_capacity(max_hits.min(256));
        let is_f2_member = |cand_v: u64| -> bool {
            if let Some(ref bf) = bloom
                && !bf.contains(cand_v)
            {
                return false;
            }
            exact_f2.contains(&cand_v)
        };

        for (t_idx_usize, &t) in targets.iter().enumerate() {
            let Ok(target_idx) = u16::try_from(t_idx_usize) else {
                break;
            };
            if t == 0 || t > max_legal {
                continue;
            }
            for &rec in &recs {
                let u = rec.divisor;
                let (q, r) = rec.div_rem(t);
                if r == 0 {
                    if q >= 1
                        && is_f2_member(q)
                        && checked_apply(Op::Mul, u, q, value_limit) == Some(t)
                    {
                        hits.push(AffineHit {
                            target_idx,
                            u_val: u,
                            v_val: q,
                            w_val: 0,
                            add_w: false,
                            exact_div: true,
                        });
                        if hits.len() >= max_hits {
                            return hits;
                        }
                    }
                    continue;
                }

                if q >= 1
                    && r <= value_limit
                    && w_matches(r, false)
                    && is_f2_member(q)
                    && let Some(prod) = checked_apply(Op::Mul, u, q, value_limit)
                    && checked_apply(Op::Add, prod, r, value_limit) == Some(t)
                {
                    hits.push(AffineHit {
                        target_idx,
                        u_val: u,
                        v_val: q,
                        w_val: r,
                        add_w: true,
                        exact_div: false,
                    });
                    if hits.len() >= max_hits {
                        return hits;
                    }
                }

                let comp = u - r;
                if comp <= value_limit - t && w_matches(comp, false) {
                    let q1 = q + 1;
                    if is_f2_member(q1)
                        && let Some(prod) = checked_apply(Op::Mul, u, q1, value_limit)
                        && checked_apply(Op::Sub, prod, comp, value_limit) == Some(t)
                    {
                        hits.push(AffineHit {
                            target_idx,
                            u_val: u,
                            v_val: q1,
                            w_val: comp,
                            add_w: false,
                            exact_div: false,
                        });
                        if hits.len() >= max_hits {
                            return hits;
                        }
                    }
                }
            }
        }

        hits
    }
}

impl AffineScanner for CpuAffineScanner {
    fn scan_affine(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
    ) -> Vec<AffineHit> {
        self.scan_affine_impl(
            u_candidates,
            f2_values,
            targets,
            value_limit,
            max_hits,
            None,
        )
    }

    fn scan_affine_filtered(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
        filter: &AffineFilter<'_>,
    ) -> Vec<AffineHit> {
        self.scan_affine_impl(
            u_candidates,
            f2_values,
            targets,
            value_limit,
            max_hits,
            Some(filter),
        )
    }
}
