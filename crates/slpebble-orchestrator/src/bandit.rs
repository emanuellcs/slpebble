//! Non-stationary discounted Gamma-Poisson Thompson Sampling bandit, novelty reheating, and 50/50 credit assignment.

use hashbrown::HashMap;
use rand::Rng;
use rand_distr::{Distribution, Gamma};
use serde::{Deserialize, Serialize};
use slpebble_core::{NodeKind, Op, ValueDag};
use slpebble_lns::LnsOpKind;
use slpebble_store::BanditArmRow;

/// Current global operator schema version; incrementing automatically resets stale posteriors.
pub const OPERATOR_VERSION: i64 = 1;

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
}

impl ArmKind {
    /// Fixed canonical list of all campaign arms.
    pub const ALL: [Self; 9] = [
        Self::LnsCone,
        Self::LnsHub,
        Self::LnsWindow,
        Self::LnsEgraph,
        Self::LnsPrune,
        Self::ConstructReseed,
        Self::Recombine,
        Self::MemeticBurst,
        Self::AffineScan,
    ];

    /// Total distinct arm count.
    pub const COUNT: usize = 9;

    /// Zero-based dense array index `0..9`.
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
            _ => None,
        }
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
            | Self::ConstructReseed => QueueKind::FastCpu,
            Self::Recombine | Self::MemeticBurst => QueueKind::HeavyCpu,
            Self::AffineScan => QueueKind::Gpu,
        }
    }

    /// Exponential discounting factor `gamma_m` for non-stationary adaptation.
    #[inline]
    #[must_use]
    pub const fn discount(self) -> f64 {
        match self {
            Self::ConstructReseed => 0.88,
            Self::LnsCone | Self::LnsHub | Self::LnsWindow | Self::LnsEgraph | Self::LnsPrune => {
                0.90
            }
            Self::Recombine | Self::MemeticBurst => 0.92,
            Self::AffineScan => 0.94,
        }
    }

    /// Default prior rate weight `beta_0` calibrated to single-quantum job duration.
    #[inline]
    #[must_use]
    pub const fn default_beta0(self) -> f64 {
        match self {
            Self::LnsPrune => 0.8,
            Self::LnsCone | Self::LnsHub | Self::LnsEgraph | Self::AffineScan => 1.0,
            Self::LnsWindow => 1.2,
            Self::ConstructReseed => 1.5,
            Self::Recombine | Self::MemeticBurst => 2.0,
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
            freshness: 1.0,
            last_spent_quanta: 0.0,
            operator_version: OPERATOR_VERSION,
        }
    }

    /// Hydrates state from a SQLite row, automatically resetting posteriors when `operator_version` mismatches.
    #[must_use]
    pub fn from_row(row: &BanditArmRow, current_version: i64) -> Self {
        let mut st = Self {
            alpha: row.alpha.max(1e-4),
            beta: row.beta.max(1e-4),
            alpha_floor: row.alpha_floor.max(0.05),
            beta_0: row.beta_0.max(0.1),
            freshness: row.freshness.clamp(0.0, 2.0),
            last_spent_quanta: row.last_spent_quanta.max(0.0),
            operator_version: row.operator_version,
        };
        st.maybe_reset_for_version(current_version);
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

    /// Resets decayed posterior statistics back to priors if `self.operator_version != current_version`.
    pub fn maybe_reset_for_version(&mut self, current_version: i64) -> bool {
        if self.operator_version == current_version {
            return false;
        }
        self.alpha = self.alpha_floor.max(0.05);
        self.beta = self.beta_0.max(0.1);
        self.freshness = 1.0;
        self.last_spent_quanta = 0.0;
        self.operator_version = current_version;
        true
    }

    /// Draws a Thompson score from `Gamma(alpha, scale = 1 / beta)`, scaled by freshness reheating
    /// and achievable headroom potential `gap^0.35`.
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
        let fresh_mult =
            1.0 + theta_fresh * self.freshness.clamp(0.0, 2.0) * (-age / tau_fresh.max(1.0)).exp();
        let gap_mult = headroom_gap.max(0.5).powf(0.35);
        lambda * fresh_mult * gap_mult
    }

    /// Applies discounted Gamma-Poisson conjugate update on observed instruction drop `delta_l` and work cost `cost_quanta`.
    pub fn update(&mut self, delta_l: f64, cost_quanta: f64, gamma: f64, puzzle_clock: f64) {
        let g = gamma.clamp(0.0, 0.9999);
        self.alpha = (g * self.alpha + (1.0 - g) * self.alpha_floor + delta_l.max(0.0)).max(1e-4);
        self.beta = (g * self.beta + (1.0 - g) * self.beta_0 + cost_quanta.max(0.05)).max(1e-4);
        self.freshness = if delta_l > 0.0 {
            (self.freshness * 0.85 + 0.5).min(2.0)
        } else {
            (self.freshness * 0.70).max(0.05)
        };
        self.last_spent_quanta = puzzle_clock;
    }

    /// Triggers novelty reheating after an orthogonal operator discovers new elites or cross-bridges.
    pub fn reheat(&mut self, boost: f64, puzzle_clock: f64) {
        self.freshness = (self.freshness + boost.max(0.0)).min(2.0);
        self.last_spent_quanta = puzzle_clock;
    }
}

/// Structural precondition inputs evaluated before allowing an arm onto a queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PuzzlePrecond {
    pub bkp_ops: usize,
    pub hard_lb: usize,
    pub elite_count: usize,
    pub bridge_count: usize,
    pub is_tiny: bool,
    pub has_novel_since_recombine: bool,
}

/// Enforces structural gating conditions (`hard_lb` saturation, `elite_count >= 2` for `Recombine`,
/// novelty gating between repeated exact solves, and skipping heavy LNS/MITM on already-optimal tiny instances).
#[must_use]
pub const fn check_precondition(arm: ArmKind, ctx: &PuzzlePrecond) -> bool {
    if ctx.bkp_ops <= ctx.hard_lb {
        return false;
    }
    match arm {
        ArmKind::Recombine => ctx.elite_count >= 2 && ctx.has_novel_since_recombine && !ctx.is_tiny,
        ArmKind::ConstructReseed => !ctx.is_tiny || ctx.bkp_ops > ctx.hard_lb,
        ArmKind::LnsCone
        | ArmKind::LnsHub
        | ArmKind::LnsWindow
        | ArmKind::LnsEgraph
        | ArmKind::LnsPrune
        | ArmKind::MemeticBurst
        | ArmKind::AffineScan => !ctx.is_tiny,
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

/// Records all canonical edges from `dag` not yet attributed under `arm`.
pub fn record_dag_edge_origins(
    dag: &ValueDag,
    arm: ArmKind,
    edge_origins: &mut HashMap<(Op, u64, u64, u64), ArmKind>,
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
            edge_origins.entry(key).or_insert(arm);
            if edge_origins.len() >= cap {
                break;
            }
        }
    }
}

/// Splits `delta_l` improvement credit cleanly: `50%` goes directly to `winner` (e.g., `Recombine`)
/// and `50%` is shared proportionally among distinct contributing arms whose edges appear in `new_dag`.
/// When zero non-winner attributed edges appear, `100%` stays with `winner`.
#[must_use]
pub fn split_delayed_credit(
    delta_l: usize,
    winner: ArmKind,
    new_dag: &ValueDag,
    edge_origins: &HashMap<(Op, u64, u64, u64), ArmKind>,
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
            if let Some(&src_arm) = edge_origins.get(&key)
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
