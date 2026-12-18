//! Layer 1 5-signal Algebraic Fingerprinter, Target Affinity Graph, and sub-cluster partitioner.

use std::time::Instant;

use hashbrown::{HashMap, HashSet};
use slpebble_core::{Op, Puzzle};
use slpebble_mitm_cpu::{U64BuildHasher, collect_b1_into};
use slpebble_num::{
    LatentBaseMatch, LinearRelation, convergents, coprime_basis, factor_into,
    find_linear_relations, find_simultaneous_diophantine_base, gcd_u64, icbrt_u64, isqrt_u64,
};

/// Whole-puzzle classification derived from the Target Affinity Graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PuzzleClass {
    /// Small targets and value limit suited for exact IDA* optimality certification.
    Tiny,
    /// Smooth or shared-prime-power targets suited for coprime-basis and VASC synthesis.
    Multiplicative,
    /// Targets linked by latent hubs, small integer ratios, LLL relations, or shared diffs.
    Shared,
    /// Weakly coupled large-scale targets suited for multi-scale dictionary MITM.
    Independent,
    /// Heterogeneous cluster structure combining structured cores and independent tails.
    Mixed,
}

/// Structural classification of a single connected cluster of targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClusterKind {
    Tiny,
    Multiplicative,
    Shared,
    Independent,
}

/// Interaction signal linking two target indices in `required_targets`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AffinityKind {
    MultiplicativeGcd,
    Divisibility,
    DiffGcd,
    RationalRatio,
    LllRelation,
    ShiftedRoot,
    B1Intersection,
}

/// Undirected affinity edge between two target nodes in `required_targets`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffinityEdge {
    pub left: usize,
    pub right: usize,
    pub kind: AffinityKind,
    pub weight: f64,
}

/// Connected cluster of target indices routed to a family-specialized constructor.
#[derive(Clone, Debug)]
pub struct TargetCluster {
    pub kind: ClusterKind,
    pub target_indices: Vec<usize>,
    pub targets: Vec<u64>,
}

/// Per-target diagnostic metadata collected by Signal 1 and Signal 3.
#[derive(Clone, Debug)]
pub struct TargetDiag {
    pub val: u64,
    pub factors: Vec<(u64, u8)>,
    pub max_prime: u64,
    pub is_smooth: bool,
    pub isqrt: u64,
    pub icbrt: u64,
}

/// Complete 5-signal diagnostic profile and partition of a [`Puzzle`].
#[derive(Clone, Debug)]
pub struct PuzzleProfile {
    /// Sorted deduplicated targets absent from `starting_values`.
    pub required_targets: Vec<u64>,
    /// Per-target diagnostics aligned with `required_targets`.
    pub target_diags: Vec<TargetDiag>,
    /// Edges connecting related targets.
    pub edges: Vec<AffinityEdge>,
    /// Partition of `required_targets` into typed clusters.
    pub clusters: Vec<TargetCluster>,
    /// Overall routing classification.
    pub puzzle_class: PuzzleClass,
    /// Number of pairwise-coprime basis atoms over `required_targets U S0`.
    pub coprime_rank: usize,
    /// Latent simultaneous Diophantine base detected by Signal 3 LLL, if any.
    pub latent_base: Option<LatentBaseMatch>,
    /// Small integer linear relations among targets detected by Signal 3 LLL.
    pub linear_relations: Vec<LinearRelation>,
    /// Dominant difference-GCD hub candidate from Signal 2.
    pub diff_gcd_hub: Option<u64>,
    /// Headroom ratio `value_limit / max(targets)`.
    pub headroom_ratio: f64,
    /// True when `value_limit <= 1.025 * max(targets)`.
    pub is_tight: bool,
    /// True when `|T| <= 4 && value_limit <= 64 && |S0| <= 4`.
    pub is_tiny: bool,
    /// Wall-clock milliseconds spent fingerprinting.
    pub elapsed_ms: f64,
}

#[derive(Default)]
struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Runs the 5-signal Algebraic Fingerprinter and builds `TargetAffinityGraph` clusters.
#[must_use]
pub fn analyze_puzzle(puzzle: &Puzzle) -> PuzzleProfile {
    let start = Instant::now();
    let required = puzzle.required_targets();
    let n = required.len();
    let headroom_ratio = puzzle.headroom_ratio();
    let is_tight = puzzle.is_tight();
    let is_tiny = n <= 4 && puzzle.value_limit <= 64 && puzzle.starting_values.len() <= 4;

    let mut target_diags = Vec::with_capacity(n);
    let mut fac_out = Vec::with_capacity(16);
    let mut fac_scratch = Vec::with_capacity(16);
    let mut smooth_count = 0usize;

    for &t in &required {
        factor_into(t, &mut fac_out, &mut fac_scratch);
        let max_prime = fac_out.last().map_or(1, |&(p, _)| p);
        let is_smooth = max_prime <= 100_000;
        if is_smooth {
            smooth_count += 1;
        }
        target_diags.push(TargetDiag {
            val: t,
            factors: fac_out.clone(),
            max_prime,
            is_smooth,
            isqrt: isqrt_u64(t),
            icbrt: icbrt_u64(t),
        });
    }

    // Signal 1: coprime basis over targets U S0.
    let mut combined = Vec::with_capacity(n + puzzle.starting_values.len());
    combined.extend_from_slice(&required);
    combined.extend_from_slice(&puzzle.starting_values);
    let coprime = coprime_basis(&combined);
    let coprime_rank = coprime.basis.len();

    let mut edges = Vec::new();
    let mut dsu = DisjointSet::new(n);

    if is_tiny || n == 0 {
        let clusters = if n == 0 {
            Vec::new()
        } else {
            vec![TargetCluster {
                kind: ClusterKind::Tiny,
                target_indices: (0..n).collect(),
                targets: required.clone(),
            }]
        };
        return PuzzleProfile {
            required_targets: required,
            target_diags,
            edges,
            clusters,
            puzzle_class: PuzzleClass::Tiny,
            coprime_rank,
            latent_base: None,
            linear_relations: Vec::new(),
            diff_gcd_hub: None,
            headroom_ratio,
            is_tight,
            is_tiny,
            elapsed_ms: start.elapsed().as_secs_f64() * 1_000.0,
        };
    }

    // Signal 1 & 2 & 3 pairwise edges.
    let mut mult_edge_count = 0usize;
    let mut shared_edge_count = 0usize;

    for i in 0..n {
        let ti = required[i];
        let max_p_i = target_diags[i].max_prime;
        for j in (i + 1)..n {
            let tj = required[j];
            if tj.is_multiple_of(ti) {
                edges.push(AffinityEdge {
                    left: i,
                    right: j,
                    kind: AffinityKind::Divisibility,
                    weight: 3.0,
                });
                dsu.union(i, j);
                mult_edge_count += 1;
            } else {
                let g = gcd_u64(ti, tj);
                let qroot = isqrt_u64(isqrt_u64(ti.min(tj)));
                if g > 1_024
                    || (qroot > 16 && g > qroot)
                    || (g > 1 && max_p_i <= 100_000 && target_diags[j].max_prime <= 100_000)
                {
                    let log_g = (64 - g.leading_zeros()) as f64;
                    edges.push(AffinityEdge {
                        left: i,
                        right: j,
                        kind: AffinityKind::MultiplicativeGcd,
                        weight: (log_g / 12.0).max(0.5),
                    });
                    dsu.union(i, j);
                    mult_edge_count += 1;
                }
            }

            // Signal 3a: continued fraction small-denominator ratio (1e-6 relative error, allowing 1/1).
            let convs = convergents(tj, ti, 48);
            for (p_conv, q_conv) in convs {
                if p_conv >= 1 && q_conv >= 1 && p_conv <= 48 && q_conv <= 48 {
                    let lhs = u128::from(p_conv) * u128::from(ti);
                    let rhs = u128::from(q_conv) * u128::from(tj);
                    let err = lhs.abs_diff(rhs);
                    if err * 1_000_000 <= u128::from(tj) {
                        edges.push(AffinityEdge {
                            left: i,
                            right: j,
                            kind: AffinityKind::RationalRatio,
                            weight: 2.5,
                        });
                        dsu.union(i, j);
                        shared_edge_count += 1;
                        break;
                    }
                }
            }

            // Signal 3b: shifted square/cube root proximity.
            if (target_diags[i].isqrt > 32
                && target_diags[i].isqrt.abs_diff(target_diags[j].isqrt) <= 16)
                || (target_diags[i].icbrt > 16
                    && target_diags[i].icbrt.abs_diff(target_diags[j].icbrt) <= 2)
            {
                edges.push(AffinityEdge {
                    left: i,
                    right: j,
                    kind: AffinityKind::ShiftedRoot,
                    weight: 1.5,
                });
                dsu.union(i, j);
                shared_edge_count += 1;
            }
        }
    }

    // Signal 2: difference-GCD probe across adjacent, stride-2, and pair differences.
    let mut diffs = Vec::with_capacity(n * 3);
    for w in required.windows(2) {
        let d = w[1] - w[0];
        if d > 1 {
            diffs.push(d);
        }
    }
    for w in required.windows(3) {
        let d = w[2] - w[0];
        if d > 1 {
            diffs.push(d);
        }
    }
    if n <= 24 {
        for i in 0..n {
            for j in (i + 3)..n {
                let d = required[j] - required[i];
                if d > 1 {
                    diffs.push(d);
                }
            }
        }
    }
    diffs.sort_unstable();
    diffs.dedup();
    let mut sampled_diffs = Vec::new();
    if diffs.len() <= 64 {
        sampled_diffs = diffs;
    } else {
        for k in 0..64 {
            sampled_diffs.push(diffs[(k * diffs.len()) / 64]);
        }
    }
    let mut diff_gcd_counts: HashMap<u64, usize, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(64, U64BuildHasher::default());
    for a in 0..sampled_diffs.len() {
        for b in (a + 1)..sampled_diffs.len() {
            let g = gcd_u64(sampled_diffs[a], sampled_diffs[b]);
            if g >= 100 {
                *diff_gcd_counts.entry(g).or_default() += 1;
            }
        }
    }
    let diff_gcd_hub = diff_gcd_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt >= 2)
        .max_by_key(|&(g, cnt)| (cnt, g))
        .map(|(g, _)| g);

    if let Some(hub) = diff_gcd_hub {
        let matching: Vec<usize> = (0..n)
            .filter(|&idx| {
                (idx > 0 && (required[idx] - required[idx - 1]).is_multiple_of(hub))
                    || (idx + 1 < n && (required[idx + 1] - required[idx]).is_multiple_of(hub))
            })
            .collect();
        for win in matching.windows(2) {
            edges.push(AffinityEdge {
                left: win[0],
                right: win[1],
                kind: AffinityKind::DiffGcd,
                weight: 2.0,
            });
            dsu.union(win[0], win[1]);
            shared_edge_count += 1;
        }
    }

    // Signal 3c: LLL simultaneous Diophantine approximation & linear relations across
    // overlapping full-range windows (size <= 8, stride 4, up to 4 evenly spaced windows).
    let mut all_windows: Vec<(usize, &[u64])> = Vec::new();
    if n >= 3 {
        if n <= 8 {
            all_windows.push((0, &required[..n]));
        } else {
            let mut offset = 0usize;
            while offset + 8 <= n {
                all_windows.push((offset, &required[offset..(offset + 8)]));
                offset += 4;
            }
            let tail_off = n - 8;
            if all_windows.last().is_none_or(|&(off, _)| off != tail_off) {
                all_windows.push((tail_off, &required[tail_off..]));
            }
        }
    }
    let mut lll_windows: Vec<(usize, &[u64])> = Vec::new();
    if all_windows.len() <= 4 {
        lll_windows = all_windows;
    } else {
        for k in 0..4 {
            let idx = (k * (all_windows.len() - 1)) / 3;
            if !lll_windows
                .iter()
                .any(|&(off, _)| off == all_windows[idx].0)
            {
                lll_windows.push(all_windows[idx]);
            }
        }
    }

    let mut best_base_score: Option<(usize, u128, LatentBaseMatch)> = None;
    for &(_, slice) in &lll_windows {
        if let Some(cand_match) = find_simultaneous_diophantine_base(slice, 64) {
            let base = cand_match.base;
            let base_128 = i128::from(base);
            let mut full_mults = Vec::with_capacity(n);
            let mut full_rems = Vec::with_capacity(n);
            let mut aligned_cnt = 0usize;
            let mut rem_sum = 0u128;
            let mut overflow = false;
            for &t in &required {
                let mult_128 = (i128::from(t) + base_128 / 2) / base_128;
                let Ok(mult_64) = i64::try_from(mult_128) else {
                    overflow = true;
                    break;
                };
                let rem = i128::from(t) - i128::from(mult_64) * base_128;
                if mult_64.unsigned_abs() > 0
                    && mult_64.unsigned_abs() <= 256
                    && rem.unsigned_abs() * 1_000 <= u128::from(base)
                {
                    aligned_cnt += 1;
                }
                rem_sum = rem_sum.saturating_add(rem.unsigned_abs());
                full_mults.push(mult_64);
                full_rems.push(rem);
            }
            if !overflow && aligned_cnt >= 3 {
                let replace = best_base_score.as_ref().is_none_or(|(best_a, best_r, _)| {
                    aligned_cnt > *best_a || (aligned_cnt == *best_a && rem_sum < *best_r)
                });
                if replace {
                    best_base_score = Some((
                        aligned_cnt,
                        rem_sum,
                        LatentBaseMatch {
                            base,
                            multipliers: full_mults,
                            remainders: full_rems,
                        },
                    ));
                }
            }
        }
    }

    let latent_base = best_base_score.map(|(_, _, m)| m);
    if let Some(ref base_match) = latent_base {
        let base_u128 = u128::from(base_match.base);
        let aligned: Vec<usize> = base_match
            .multipliers
            .iter()
            .zip(base_match.remainders.iter())
            .enumerate()
            .filter_map(|(idx, (&m, &r))| {
                if m.unsigned_abs() > 0
                    && m.unsigned_abs() <= 256
                    && r.unsigned_abs() * 1_000 <= base_u128
                {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();
        if aligned.len() >= 3 {
            for win in aligned.windows(2) {
                edges.push(AffinityEdge {
                    left: win[0],
                    right: win[1],
                    kind: AffinityKind::LllRelation,
                    weight: 3.0,
                });
                dsu.union(win[0], win[1]);
                shared_edge_count += 1;
            }
        }
    }

    let mut linear_relations = Vec::new();
    for &(offset, slice) in &lll_windows {
        for rel in find_linear_relations(slice, 12) {
            if rel.residual.unsigned_abs() <= 1_000_000 {
                let active: Vec<usize> = rel
                    .coeffs
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, &c)| if c != 0 { Some(offset + idx) } else { None })
                    .collect();
                for win in active.windows(2) {
                    edges.push(AffinityEdge {
                        left: win[0],
                        right: win[1],
                        kind: AffinityKind::LllRelation,
                        weight: 2.0,
                    });
                    dsu.union(win[0], win[1]);
                    shared_edge_count += 1;
                }
            }
            let mut full_coeffs = vec![0i64; n];
            for (local_i, &c) in rel.coeffs.iter().enumerate() {
                full_coeffs[offset + local_i] = c;
            }
            linear_relations.push(LinearRelation {
                coeffs: full_coeffs,
                residual: rel.residual,
            });
        }
    }

    // Signal 4: B1(t_i, S0 U F1_sample) intersection graph.
    let small_pool = build_signal4_pool(&puzzle.starting_values, puzzle.value_limit);
    let mut b1_to_targets: HashMap<u64, Vec<usize>, U64BuildHasher> =
        HashMap::with_capacity_and_hasher(n * 32, U64BuildHasher::default());
    let mut b1_buf = Vec::with_capacity(256);
    for (idx, &t) in required.iter().enumerate() {
        collect_b1_into(t, &small_pool, puzzle.value_limit, &mut b1_buf);
        for &u in &b1_buf {
            if u > 1 {
                b1_to_targets.entry(u).or_default().push(idx);
            }
        }
    }
    for (&u_val, hits) in &b1_to_targets {
        if hits.len() >= 2 && hits.len() <= 16 && u_val > 10 {
            for win in hits.windows(2) {
                edges.push(AffinityEdge {
                    left: win[0],
                    right: win[1],
                    kind: AffinityKind::B1Intersection,
                    weight: 1.5,
                });
                dsu.union(win[0], win[1]);
                shared_edge_count += 1;
            }
        }
    }

    // Partition components into TargetClusters.
    let mut comp_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for i in 0..n {
        comp_map.entry(dsu.find(i)).or_default().push(i);
    }
    let mut components: Vec<Vec<usize>> = comp_map.into_values().collect();
    components.sort_by_key(|c| c[0]);

    let mut edge_by_node: Vec<Vec<AffinityKind>> = vec![Vec::new(); n];
    for e in &edges {
        edge_by_node[e.left].push(e.kind);
        edge_by_node[e.right].push(e.kind);
    }

    let mut clusters = Vec::with_capacity(components.len());
    let mut has_mult_cluster = false;
    let mut has_shared_cluster = false;
    let mut has_indep_cluster = false;

    for indices in components {
        let targets: Vec<u64> = indices.iter().map(|&i| required[i]).collect();
        let comp_smooth = indices
            .iter()
            .filter(|&&i| target_diags[i].is_smooth)
            .count();
        let mut comp_mult_edges = 0usize;
        let mut comp_shared_edges = 0usize;
        for &idx in &indices {
            for &ek in &edge_by_node[idx] {
                match ek {
                    AffinityKind::MultiplicativeGcd | AffinityKind::Divisibility => {
                        comp_mult_edges += 1;
                    }
                    AffinityKind::DiffGcd
                    | AffinityKind::RationalRatio
                    | AffinityKind::LllRelation
                    | AffinityKind::ShiftedRoot
                    | AffinityKind::B1Intersection => {
                        comp_shared_edges += 1;
                    }
                }
            }
        }

        let kind = if comp_smooth * 2 >= indices.len() && comp_mult_edges >= comp_shared_edges {
            has_mult_cluster = true;
            ClusterKind::Multiplicative
        } else if comp_shared_edges > 0 && indices.len() >= 2 {
            has_shared_cluster = true;
            ClusterKind::Shared
        } else {
            has_indep_cluster = true;
            ClusterKind::Independent
        };
        clusters.push(TargetCluster {
            kind,
            target_indices: indices,
            targets,
        });
    }

    let structured_frac = (smooth_count + shared_edge_count.min(n)) as f64 / (n.max(1) as f64);
    let puzzle_class = if smooth_count * 4 >= n * 3
        || (coprime_rank * 2 <= n.saturating_add(puzzle.starting_values.len())
            && mult_edge_count > shared_edge_count)
    {
        if has_indep_cluster
            && clusters
                .iter()
                .filter(|c| c.kind == ClusterKind::Independent)
                .map(|c| c.targets.len())
                .sum::<usize>()
                * 4
                >= n
        {
            PuzzleClass::Mixed
        } else {
            PuzzleClass::Multiplicative
        }
    } else if (has_mult_cluster || has_shared_cluster) && has_indep_cluster {
        PuzzleClass::Mixed
    } else if shared_edge_count >= (n / 2).max(2) || latent_base.is_some() || diff_gcd_hub.is_some()
    {
        PuzzleClass::Shared
    } else if structured_frac >= 0.45 && (has_mult_cluster || has_shared_cluster) {
        PuzzleClass::Mixed
    } else {
        PuzzleClass::Independent
    };

    PuzzleProfile {
        required_targets: required,
        target_diags,
        edges,
        clusters,
        puzzle_class,
        coprime_rank,
        latent_base,
        linear_relations,
        diff_gcd_hub,
        headroom_ratio,
        is_tight,
        is_tiny,
        elapsed_ms: start.elapsed().as_secs_f64() * 1_000.0,
    }
}

fn build_signal4_pool(starting_values: &[u64], value_limit: u64) -> Vec<u64> {
    let mut base: Vec<u64> = starting_values
        .iter()
        .copied()
        .filter(|&v| v > 0 && v <= value_limit)
        .collect();
    base.sort_unstable();
    base.dedup();

    let mut seen: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(128, U64BuildHasher::default());
    let mut out = Vec::with_capacity(96);
    for &v in &base {
        if seen.insert(v) {
            out.push(v);
        }
    }

    for i in 0..base.len() {
        let a = base[i];
        for &op in &[Op::Add, Op::Sub, Op::Mul, Op::Div] {
            for &b in &base[i..] {
                for (l, r) in if op.is_commutative() || a == b {
                    vec![(a, b)]
                } else {
                    vec![(a, b), (b, a)]
                } {
                    if let Some(res) = slpebble_core::checked_apply(op, l, r, value_limit)
                        && seen.insert(res)
                    {
                        out.push(res);
                        if out.len() >= 96 {
                            out.sort_unstable();
                            return out;
                        }
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out
}
