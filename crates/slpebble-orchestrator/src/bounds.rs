//! Tier A certified hard lower bounds and serializable structural puzzle features.

use hashbrown::HashSet;
use serde::{Deserialize, Serialize};
use slpebble_core::{Op, Puzzle, checked_apply};
use slpebble_mitm_cpu::U64BuildHasher;

use slpebble_construct::{ClusterKind, PuzzleClass, PuzzleProfile};

/// Feature summary for one connected component inside a `PuzzleProfile`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterFeature {
    /// Lowercase cluster class (`tiny`, `multiplicative`, `shared`, `independent`).
    pub kind: String,
    /// Number of required targets inside this cluster.
    pub count: usize,
    /// Mean bit-length of required targets in this cluster.
    pub mean_bits: f64,
}

/// Complete structural feature vector persisted in `puzzles.fingerprint_json` and used
/// for within-family achievable-floor calibration without touching practice-set proportions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PuzzleFeatures {
    /// Lowercase fingerprinter class (`tiny`, `multiplicative`, `shared`, `independent`, `mixed`).
    pub class_tag: String,
    /// Count of deduplicated required targets absent from `starting_values`.
    pub n_req: usize,
    /// Count of starting values.
    pub n_start: usize,
    /// Mean bit width of `required_targets`.
    pub mean_bits: f64,
    /// Maximum bit width across `required_targets`.
    pub max_bits: f64,
    /// Bernstein coprime-basis rank over `required_targets U S0`.
    pub coprime_rank: usize,
    /// Undirected Target Affinity Graph density in `[0.0, 1.0]`.
    pub edge_density: f64,
    /// Fraction of required targets flagged `B`-smooth.
    pub smooth_frac: f64,
    /// True when `value_limit <= 1.025 * max(targets)`.
    pub is_tight: bool,
    /// True when tiny exact search regime applies.
    pub is_tiny: bool,
    /// Per-cluster structural breakdown preserving component heterogeneity on `mixed` puzzles.
    pub clusters: Vec<ClusterFeature>,
}

/// Canonical lowercase tag for a [`ClusterKind`].
#[must_use]
pub const fn cluster_kind_tag(kind: ClusterKind) -> &'static str {
    match kind {
        ClusterKind::Tiny => "tiny",
        ClusterKind::Multiplicative => "multiplicative",
        ClusterKind::Shared => "shared",
        ClusterKind::Independent => "independent",
    }
}

/// Canonical lowercase tag for a [`PuzzleClass`].
#[must_use]
pub const fn puzzle_class_tag(class: PuzzleClass) -> &'static str {
    match class {
        PuzzleClass::Tiny => "tiny",
        PuzzleClass::Multiplicative => "multiplicative",
        PuzzleClass::Shared => "shared",
        PuzzleClass::Independent => "independent",
        PuzzleClass::Mixed => "mixed",
    }
}

#[inline]
const fn bit_len_u64(v: u64) -> f64 {
    (64 - v.leading_zeros()) as f64
}

/// Extracts [`PuzzleFeatures`] from `puzzle` and its analyzed [`PuzzleProfile`].
#[must_use]
pub fn extract_features(puzzle: &Puzzle, profile: &PuzzleProfile) -> PuzzleFeatures {
    let req = &profile.required_targets;
    let n_req = req.len();
    let (mean_bits, max_bits) = if req.is_empty() {
        (0.0, 0.0)
    } else {
        let mut sum = 0.0;
        let mut mx = 0.0f64;
        for &t in req {
            let b = bit_len_u64(t);
            sum += b;
            mx = mx.max(b);
        }
        (sum / (n_req as f64), mx)
    };

    let edge_density = if n_req >= 2 {
        let max_edges = (n_req * (n_req - 1)) / 2;
        ((profile.edges.len() as f64) / (max_edges as f64)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let smooth_frac = if profile.target_diags.is_empty() {
        0.0
    } else {
        let smooth = profile.target_diags.iter().filter(|d| d.is_smooth).count();
        (smooth as f64) / (profile.target_diags.len() as f64)
    };

    let clusters = profile
        .clusters
        .iter()
        .map(|c| {
            let c_mean = if c.targets.is_empty() {
                0.0
            } else {
                let s: f64 = c.targets.iter().copied().map(bit_len_u64).sum();
                s / (c.targets.len() as f64)
            };
            ClusterFeature {
                kind: cluster_kind_tag(c.kind).to_owned(),
                count: c.targets.len(),
                mean_bits: c_mean,
            }
        })
        .collect();

    PuzzleFeatures {
        class_tag: puzzle_class_tag(profile.puzzle_class).to_owned(),
        n_req,
        n_start: puzzle.starting_values.len(),
        mean_bits,
        max_bits,
        coprime_rank: profile.coprime_rank,
        edge_density,
        smooth_frac,
        is_tight: profile.is_tight,
        is_tiny: profile.is_tiny,
        clusters,
    }
}

/// Computes a Tier A mathematically certified lower bound on valid program length for `puzzle`,
/// taking `max(existing_lb, h1, h2, h3)` where:
/// - `h1`: count of distinct required targets absent from `starting_values`;
/// - `h2`: minimum steps needed to reach `max(targets)` under repeated squaring/doubling capped by `value_limit`;
/// - `h3`: disjoint-`F1(S0)` step penalty (`h1 + 1` whenever no required target is 1-step reachable from `S0`,
///   and `3` when `|req| == 1` is also unreachable from `F1(S0) x (S0 U {self})`).
#[must_use]
pub fn compute_hard_lb(puzzle: &Puzzle, existing_lb: usize) -> usize {
    let req = puzzle.required_targets();
    if req.is_empty() {
        return existing_lb;
    }

    let h1 = req.len();

    // Squaring-growth envelope from max(starting_values) toward max(req).
    let max_start = puzzle.starting_values.iter().copied().max().unwrap_or(1) as u128;
    let max_req = *req.last().unwrap_or(&1) as u128;
    let limit = puzzle.value_limit as u128;
    let mut horizon = max_start;
    let mut h2 = 0usize;
    while horizon < max_req && h2 < 128 {
        let sq = horizon.saturating_mul(horizon);
        let dbl = horizon.saturating_mul(2);
        horizon = sq.max(dbl).min(limit);
        h2 += 1;
        if horizon == limit {
            break;
        }
    }

    // Enumerate distinct starting values and their 1-step F1(S0) closure.
    let mut starts = puzzle.starting_values.clone();
    starts.sort_unstable();
    starts.dedup();
    let start_set: HashSet<u64, U64BuildHasher> = starts.iter().copied().collect();
    let mut f1_set: HashSet<u64, U64BuildHasher> = HashSet::with_capacity_and_hasher(
        starts.len().saturating_mul(starts.len()).max(16),
        U64BuildHasher::default(),
    );

    for (i, &a) in starts.iter().enumerate() {
        for &b in &starts[i..] {
            for op in [Op::Add, Op::Mul, Op::Sub, Op::Div] {
                if let Some(v) = checked_apply(op, a, b, puzzle.value_limit)
                    && !start_set.contains(&v)
                {
                    f1_set.insert(v);
                }
                if !op.is_commutative()
                    && a != b
                    && let Some(v) = checked_apply(op, b, a, puzzle.value_limit)
                    && !start_set.contains(&v)
                {
                    f1_set.insert(v);
                }
            }
        }
    }

    let any_f1_target = req.iter().any(|t| f1_set.contains(t));
    let mut h3 = if any_f1_target { h1 } else { h1 + 1 };

    // When only one target exists and step 1 cannot hit it, a 2-step program must combine some
    // step-1 value `x in F1(S0)` with either `x` itself or an element of `S0`.
    if h1 == 1 && !any_f1_target {
        let target = req[0];
        let mut reachable_in_2 = false;
        'search2: for &x in &f1_set {
            for &b in std::iter::once(&x).chain(starts.iter()) {
                for op in [Op::Add, Op::Mul, Op::Sub, Op::Div] {
                    if checked_apply(op, x, b, puzzle.value_limit) == Some(target)
                        || (!op.is_commutative()
                            && x != b
                            && checked_apply(op, b, x, puzzle.value_limit) == Some(target))
                    {
                        reachable_in_2 = true;
                        break 'search2;
                    }
                }
            }
        }
        if !reachable_in_2 {
            h3 = h3.max(3);
        }
    }

    existing_lb.max(h1).max(h2).max(h3)
}
