//! Non-stationary discounted Gamma-Poisson Thompson Sampling bandit, novelty reheating, and 50/50 credit assignment.

use hashbrown::HashMap;
use rand::Rng;
use rand_distr::{Distribution, Gamma};
use serde::{Deserialize, Serialize};
use slpebble_core::{NodeKind, Op, ValueDag};
use slpebble_lns::LnsOpKind;
use slpebble_store::BanditArmRow;

/// Current global operator schema version; incrementing automatically resets stale posteriors.
pub const OPERATOR_VERSION: i64 = 2;

/// Puzzle difficulty/size bucket for two-level per-queue bandit selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PuzzleBucket {
    Tiny,
    SmallLt80,
    Medium80To149,
    LargeTight150Plus,
}

impl PuzzleBucket {
    /// Canonical list of all puzzle buckets.
    pub const ALL: [Self; 4] = [
        Self::Tiny,
        Self::SmallLt80,
        Self::Medium80To149,
        Self::LargeTight150Plus,
    ];

    /// Total distinct bucket count.
    pub const COUNT: usize = 4;

    /// Zero-based dense array index `0..4`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Tiny => 0,
            Self::SmallLt80 => 1,
            Self::Medium80To149 => 2,
            Self::LargeTight150Plus => 3,
        }
    }

    /// Classifies a puzzle into its bandit bucket from size and register tightness.
    #[inline]
    #[must_use]
    pub const fn classify(is_tiny: bool, bkp_ops: usize, peak_regs: u8) -> Self {
        if is_tiny {
            Self::Tiny
        } else if bkp_ops >= 150 || peak_regs >= 46 {
            Self::LargeTight150Plus
        } else if bkp_ops < 80 {
            Self::SmallLt80
        } else {
            Self::Medium80To149
        }
    }
}

/// Execution queue partition matching heterogeneous hardware resources.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QueueKind {
    FastCpu,
    HeavyCpu,
    Gpu,
}

/// Complete catalog of campaign solver/operator arms managed by the Thompson bandit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArmKind {
    LnsCone,
    LnsHub,
    LnsWindow,
    LnsEgraph,
    LnsPrune,
    ConstructReseed,
    Recombine,
    MemeticBurst,
    AffineScan,
    Triwalk,
    TriwalkRegAware,
    McSplit,
    DeepRebuild,
}

impl ArmKind {
    /// Fixed canonical list of all campaign arms.
    pub const ALL: [Self; 13] = [
        Self::LnsCone,
        Self::LnsHub,
        Self::LnsWindow,
        Self::LnsEgraph,
        Self::LnsPrune,
        Self::ConstructReseed,
        Self::Recombine,
        Self::MemeticBurst,
        Self::AffineScan,
        Self::Triwalk,
        Self::TriwalkRegAware,
        Self::McSplit,
        Self::DeepRebuild,
    ];

    /// Total distinct arm count.
    pub const COUNT: usize = 13;

    /// Zero-based dense array index `0..13`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::LnsCone => 0,
            Self::LnsHub => 1,
            Self::LnsWindow => 2,
            Self::LnsEgraph => 3,
            Self::LnsPrune => 4,
            Self::ConstructReseed => 5,
            Self::Recombine => 6,
            Self::MemeticBurst => 7,
            Self::AffineScan => 8,
            Self::Triwalk => 9,
            Self::TriwalkRegAware => 10,
            Self::McSplit => 11,
            Self::DeepRebuild => 12,
        }
    }

    /// Canonical snake-case name persisted in SQLite `bandit_stats.arm` and provenance logs.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LnsCone => "lns_cone",
            Self::LnsHub => "lns_hub",
            Self::LnsWindow => "lns_window",
            Self::LnsEgraph => "lns_egraph",
            Self::LnsPrune => "lns_prune",
            Self::ConstructReseed => "construct_reseed",
            Self::Recombine => "recombine",
            Self::MemeticBurst => "memetic_burst",
            Self::AffineScan => "affine_scan",
            Self::Triwalk => "triwalk",
            Self::TriwalkRegAware => "triwalk_reg_aware",
            Self::McSplit => "mc_split",
            Self::DeepRebuild => "deep_rebuild",
        }
    }

    /// Parses canonical snake-case or provenance substrings into an [`ArmKind`].
    #[must_use]
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s {
            "lns_cone" => Some(Self::LnsCone),
            "lns_hub" => Some(Self::LnsHub),
            "lns_window" => Some(Self::LnsWindow),
            "lns_egraph" => Some(Self::LnsEgraph),
            "lns_prune" => Some(Self::LnsPrune),
            "construct_reseed" => Some(Self::ConstructReseed),
            "recombine" => Some(Self::Recombine),
            "memetic_burst" => Some(Self::MemeticBurst),
            "affine_scan" => Some(Self::AffineScan),
            "triwalk" => Some(Self::Triwalk),
            "triwalk_reg_aware" => Some(Self::TriwalkRegAware),
            "mc_split" => Some(Self::McSplit),
            "deep_rebuild" => Some(Self::DeepRebuild),
            _ => None,
        }
    }

    /// Returns `true` when this arm generates new constructive lineages.
    #[inline]
    #[must_use]
    pub const fn is_lineage_arm(self) -> bool {
        matches!(self, Self::ConstructReseed)
    }

    /// Maps an [`LnsOpKind`] into its corresponding bandit arm.
    #[inline]
    #[must_use]
    pub const fn from_lns(op: LnsOpKind) -> Self {
        match op {
            LnsOpKind::JointConeCut => Self::LnsCone,
            LnsOpKind::HubPerturb => Self::LnsHub,
            LnsOpKind::WindowOrderBeam => Self::LnsWindow,
            LnsOpKind::EgraphRewrite => Self::LnsEgraph,
            LnsOpKind::PruneAndSqueeze => Self::LnsPrune,
        }
    }

    /// Target hardware execution queue for this arm.
    #[inline]
    #[must_use]
    pub const fn queue(self) -> QueueKind {
        match self {
            Self::LnsCone
            | Self::LnsHub
            | Self::LnsWindow
            | Self::LnsEgraph
            | Self::LnsPrune
            | Self::ConstructReseed
            | Self::Triwalk
            | Self::TriwalkRegAware
            | Self::McSplit => QueueKind::FastCpu,
            Self::Recombine | Self::MemeticBurst => QueueKind::HeavyCpu,
            Self::AffineScan | Self::DeepRebuild => QueueKind::Gpu,
        }
    }

    /// Exponential discounting factor `gamma_m` for non-stationary adaptation.
    #[inline]
    #[must_use]
    pub const fn discount(self) -> f64 {
        match self {
            Self::ConstructReseed => 0.88,
            Self::LnsCone
            | Self::LnsHub
            | Self::LnsWindow
            | Self::LnsEgraph
            | Self::LnsPrune
            | Self::Triwalk
            | Self::TriwalkRegAware
            | Self::McSplit => 0.90,
            Self::Recombine | Self::MemeticBurst | Self::DeepRebuild => 0.92,
            Self::AffineScan => 0.94,
        }
    }

    /// Default prior rate weight `beta_0` calibrated in wall-seconds.
    #[inline]
    #[must_use]
    pub const fn default_beta0(self) -> f64 {
        match self {
            Self::McSplit => 0.15,
            Self::LnsPrune => 0.25,
            Self::LnsCone | Self::LnsHub | Self::LnsEgraph | Self::LnsWindow => 0.5,
            Self::Triwalk | Self::AffineScan | Self::DeepRebuild => 0.8,
            Self::TriwalkRegAware | Self::ConstructReseed => 1.0,
            Self::Recombine | Self::MemeticBurst => 1.5,
        }
    }
}

/// Per-`(puzzle, arm)` non-stationary Gamma-Poisson state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmState {
    pub alpha: f64,
    pub beta: f64,
    pub alpha_floor: f64,
    pub beta_0: f64,
    pub freshness: f64,
    pub last_spent_quanta: f64,
    pub operator_version: i64,
}

impl ArmState {
    /// Initializes a fresh prior with shape `alpha_floor` and rate `beta_0`.
    #[must_use]
    pub fn new_prior(alpha_floor: f64, beta_0: f64) -> Self {
        let af = alpha_floor.max(0.05);
        let b0 = beta_0.max(0.1);
        Self {
            alpha: af,
            beta: b0,
            alpha_floor: af,
            beta_0: b0,
            freshness: 0.0,
            last_spent_quanta: 0.0,
            operator_version: OPERATOR_VERSION,
        }
    }

    /// Hydrates state from a SQLite row, automatically resetting posteriors to the row's priors on version mismatch.
    #[must_use]
    pub fn from_row(row: &BanditArmRow, current_version: i64) -> Self {
        Self::from_row_with_priors(row, row.alpha_floor, row.beta_0, current_version)
    }

    /// Hydrates state from a SQLite row, overwriting priors and resetting posteriors when `operator_version` mismatches.
    #[must_use]
    pub fn from_row_with_priors(
        row: &BanditArmRow,
        fresh_alpha_floor: f64,
        fresh_beta_0: f64,
        current_version: i64,
    ) -> Self {
        let mut st = Self {
            alpha: row.alpha.max(1e-4),
            beta: row.beta.max(1e-4),
            alpha_floor: row.alpha_floor.max(0.05),
            beta_0: row.beta_0.max(0.1),
            freshness: row.freshness.clamp(0.0, 2.0),
            last_spent_quanta: row.last_spent_quanta.max(0.0),
            operator_version: row.operator_version,
        };
        st.maybe_reset_for_version_with_priors(current_version, fresh_alpha_floor, fresh_beta_0);
        st
    }

    /// Converts into a SQLite persistence record.
    #[must_use]
    pub fn to_row(&self, puzzle_id: &str, arm: ArmKind) -> BanditArmRow {
        BanditArmRow {
            puzzle_id: puzzle_id.to_owned(),
            arm: arm.as_str().to_owned(),
            alpha: self.alpha,
            beta: self.beta,
            alpha_floor: self.alpha_floor,
            beta_0: self.beta_0,
            freshness: self.freshness,
            last_spent_quanta: self.last_spent_quanta,
            operator_version: self.operator_version,
        }
    }

    /// Resets decayed posterior statistics back to stored priors if `self.operator_version != current_version`.
    pub fn maybe_reset_for_version(&mut self, current_version: i64) -> bool {
        self.maybe_reset_for_version_with_priors(current_version, self.alpha_floor, self.beta_0)
    }

    /// Resets decayed posterior statistics and overwrites priors with fresh values when `operator_version` mismatches.
    pub fn maybe_reset_for_version_with_priors(
        &mut self,
        current_version: i64,
        fresh_alpha_floor: f64,
        fresh_beta_0: f64,
    ) -> bool {
        if self.operator_version == current_version {
            return false;
        }
        let af = fresh_alpha_floor.max(0.05);
        let b0 = fresh_beta_0.max(0.1);
        self.alpha_floor = af;
        self.beta_0 = b0;
        self.alpha = af;
        self.beta = b0;
        self.freshness = 0.0;
        self.last_spent_quanta = 0.0;
        self.operator_version = current_version;
        true
    }

    /// Draws a Thompson score from `Gamma(alpha, scale = 1 / beta)`, scaled by a staleness
    /// exploration bonus (growing with idle age), separate novelty reheat bonus, and `gap^0.35`.
    pub fn sample_score(
        &self,
        rng: &mut impl Rng,
        puzzle_clock: f64,
        headroom_gap: f64,
        theta_fresh: f64,
        tau_fresh: f64,
    ) -> f64 {
        let shape = self.alpha.max(1e-4);
        let scale = 1.0 / self.beta.max(1e-4);
        let lambda = Gamma::new(shape, scale).map_or(shape * scale, |d| d.sample(rng));
        let age = (puzzle_clock - self.last_spent_quanta).max(0.0);
        let stale_bonus = theta_fresh * (1.0 - (-age / tau_fresh.max(1.0)).exp());
        let reheat_mult = theta_fresh * self.freshness.clamp(0.0, 2.0);
        let gap_mult = headroom_gap.max(0.5).powf(0.35);
        lambda * (1.0 + stale_bonus + reheat_mult) * gap_mult
    }

    /// Applies discounted Gamma-Poisson conjugate update using true wall-second cost (`>= 0.005 s`).
    pub fn update(&mut self, delta_l: f64, cost_sec: f64, gamma: f64, puzzle_clock: f64) {
        let g = gamma.clamp(0.0, 0.9999);
        self.alpha = (g * self.alpha + (1.0 - g) * self.alpha_floor + delta_l.max(0.0)).max(1e-4);
        self.beta = (g * self.beta + (1.0 - g) * self.beta_0 + cost_sec.max(0.005)).max(1e-4);
        self.freshness = (self.freshness * 0.5).clamp(0.0, 2.0);
        self.last_spent_quanta = puzzle_clock;
    }

    /// Credits delayed provenance reward without discounting `alpha`, charging `beta`, or resetting staleness.
    pub fn credit_only(&mut self, delta_l: f64) {
        self.alpha = (self.alpha + delta_l.max(0.0)).max(1e-4);
    }

    /// Triggers novelty reheating after an orthogonal operator discovers new elites or cross-bridges,
    /// without overwriting `last_spent_quanta`.
    pub fn reheat(&mut self, boost: f64, _puzzle_clock: f64) {
        self.freshness = (self.freshness + boost.max(0.0)).min(2.0);
    }
}

/// Structural precondition inputs evaluated before allowing an arm onto a queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PuzzlePrecond {
    pub bkp_ops: usize,
    pub hard_lb: usize,
    pub peak_regs: u8,
    pub elite_count: usize,
    pub bridge_count: usize,
    pub is_tiny: bool,
    pub has_novel_since_recombine: bool,
    pub has_novel_since_mc_split: bool,
}

/// Enforces structural gating conditions (`hard_lb` saturation, `elite_count >= 2` for `Recombine`/`McSplit`,
/// novelty gating between repeated exact/crossover solves, and register-tightness gating for `TriwalkRegAware`).
#[must_use]
pub const fn check_precondition(arm: ArmKind, ctx: &PuzzlePrecond) -> bool {
    if ctx.bkp_ops <= ctx.hard_lb {
        return false;
    }
    match arm {
        ArmKind::Recombine => ctx.elite_count >= 2 && ctx.has_novel_since_recombine && !ctx.is_tiny,
        ArmKind::McSplit => ctx.elite_count >= 2 && ctx.has_novel_since_mc_split && !ctx.is_tiny,
        ArmKind::TriwalkRegAware => !ctx.is_tiny && (ctx.bkp_ops >= 90 || ctx.peak_regs >= 42),
        ArmKind::ConstructReseed => !ctx.is_tiny || ctx.bkp_ops > ctx.hard_lb,
        ArmKind::LnsCone
        | ArmKind::LnsHub
        | ArmKind::LnsWindow
        | ArmKind::LnsEgraph
        | ArmKind::LnsPrune
        | ArmKind::MemeticBurst
        | ArmKind::AffineScan
        | ArmKind::Triwalk
        | ArmKind::DeepRebuild => !ctx.is_tiny,
    }
}

/// Normalizes commutative arithmetic edges so provenance lookup matches canonicalized hyperedges.
#[inline]
#[must_use]
pub const fn canonical_edge_key(
    op: Op,
    left_val: u64,
    right_val: u64,
    result_val: u64,
) -> (Op, u64, u64, u64) {
    if op.is_commutative() && left_val > right_val {
        (op, right_val, left_val, result_val)
    } else {
        (op, left_val, right_val, result_val)
    }
}

/// Marks all canonical edges from an initial baseline/BKP DAG as `None` so subsequent arms
/// never receive delayed credit for pre-existing baseline edges.
pub fn seed_baseline_edges(
    dag: &ValueDag,
    edge_origins: &mut HashMap<(Op, u64, u64, u64), Option<ArmKind>>,
    cap: usize,
) {
    if edge_origins.len() >= cap {
        return;
    }
    for node in &dag.nodes {
        if let NodeKind::Op { op, left, right } = node.kind {
            let key = canonical_edge_key(
                op,
                dag.nodes[left.index()].val,
                dag.nodes[right.index()].val,
                node.val,
            );
            edge_origins.entry(key).or_insert(None);
            if edge_origins.len() >= cap {
                break;
            }
        }
    }
}

/// Records all canonical edges from `dag` not yet attributed (preserving `None` baseline markers).
pub fn record_dag_edge_origins(
    dag: &ValueDag,
    arm: ArmKind,
    edge_origins: &mut HashMap<(Op, u64, u64, u64), Option<ArmKind>>,
    cap: usize,
) {
    if edge_origins.len() >= cap {
        return;
    }
    for node in &dag.nodes {
        if let NodeKind::Op { op, left, right } = node.kind {
            let key = canonical_edge_key(
                op,
                dag.nodes[left.index()].val,
                dag.nodes[right.index()].val,
                node.val,
            );
            edge_origins.entry(key).or_insert(Some(arm));
            if edge_origins.len() >= cap {
                break;
            }
        }
    }
}

/// Splits `delta_l` improvement credit cleanly: `50%` goes directly to `winner`
/// and `50%` is shared proportionally among distinct non-baseline contributing arms whose edges appear in `new_dag`.
/// When zero non-baseline non-winner attributed edges appear, `100%` stays with `winner`.
#[must_use]
pub fn split_delayed_credit(
    delta_l: usize,
    winner: ArmKind,
    new_dag: &ValueDag,
    edge_origins: &HashMap<(Op, u64, u64, u64), Option<ArmKind>>,
) -> Vec<(ArmKind, f64)> {
    if delta_l == 0 {
        return Vec::new();
    }
    let total = delta_l as f64;
    let mut votes = [0usize; ArmKind::COUNT];
    let mut total_votes = 0usize;

    for node in &new_dag.nodes {
        if let NodeKind::Op { op, left, right } = node.kind {
            let key = canonical_edge_key(
                op,
                new_dag.nodes[left.index()].val,
                new_dag.nodes[right.index()].val,
                node.val,
            );
            if let Some(&Some(src_arm)) = edge_origins.get(&key)
                && src_arm != winner
            {
                votes[src_arm.index()] += 1;
                total_votes += 1;
            }
        }
    }

    if total_votes == 0 {
        return vec![(winner, total)];
    }

    let mut credits = Vec::with_capacity(ArmKind::COUNT);
    let winner_share = 0.5 * total;
    credits.push((winner, winner_share));
    let contrib_pool = 0.5 * total;
    for arm in ArmKind::ALL {
        let v = votes[arm.index()];
        if v > 0 {
            credits.push((arm, contrib_pool * (v as f64) / (total_votes as f64)));
        }
    }
    credits
}
