//! Structural health potential, Simulated Annealing plateau walker, and 3-wave memetic loop.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use hashbrown::HashSet;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use slpebble_core::{CandidateDag, NodeKind, Puzzle, ValueDag};
use slpebble_cpsat::{BackendChoice, RecombineConfig, recombine_candidates};
use slpebble_mitm_cpu::{AffineScanner, U64BuildHasher};
use slpebble_store::HypergraphBridge;

use crate::archive::EliteArchive;
use crate::context::LnsWorkspace;
use crate::mc_split::mc_split_archive;
use crate::ops::{
    LnsOpKind, egraph_rewrite_with, hub_perturb_with, joint_cone_cut_with, prune_and_squeeze,
    window_order_beam_with,
};
use crate::triwalk::{TriwalkConfig, run_triwalk};

/// Structural health tie-breaking potential Phi(G) for zero-delta Simulated Annealing walks.
///
/// Lower values are structurally healthier (lower register pressure, fewer fragile single-use
/// intermediates, lower bit widths, and wider hub scale spread).
#[must_use]
pub fn health_potential(dag: &ValueDag, peak_regs: u8, req_targets: &[u64]) -> f64 {
    if dag.op_count() == 0 {
        return 0.0;
    }
    let req_set: HashSet<u64, U64BuildHasher> = req_targets.iter().copied().collect();
    let n = dag.nodes.len();
    let mut out_deg = vec![0usize; n];
    for node in &dag.nodes {
        if let NodeKind::Op { left, right, .. } = node.kind {
            out_deg[left.index()] += 1;
            if right != left {
                out_deg[right.index()] += 1;
            }
        }
    }

    let mut singleton_non_targets = 0usize;
    let mut hub_buckets = [false; 65];
    for (idx, node) in dag.nodes.iter().enumerate() {
        if !matches!(node.kind, NodeKind::Op { .. }) {
            continue;
        }
        if out_deg[idx] == 1 && !req_set.contains(&node.val) {
            singleton_non_targets += 1;
        }
        if out_deg[idx] >= 2 {
            let b = (64 - node.val.leading_zeros()).min(64) as usize;
            hub_buckets[b] = true;
        }
    }
    let distinct_hub_scales = hub_buckets.iter().filter(|&&b| b).count();
    let avg_bits = dag.bit_sum() as f64 / (dag.op_count().max(1) as f64);

    0.05 * f64::from(peak_regs) + 0.01 * (singleton_non_targets as f64) + 1e-4 * avg_bits
        - 0.02 * (distinct_hub_scales as f64)
}

/// Configuration for LNS bursts and the 3-wave memetic optimization loop.
#[derive(Clone, Debug)]
pub struct MemeticConfig {
    /// Total per-puzzle LNS wall-clock budget in seconds.
    pub lns_time_secs: f64,
    /// Optional Wave 2 exact Steiner-DAG recombination timeout in seconds (`0.0` disables Wave 2).
    pub recombine_time_secs: f64,
    /// Exact backend used during Wave 2 recombination.
    pub recombine_backend: BackendChoice,
    /// Solver worker threads for Wave 2 recombination.
    pub recombine_workers: usize,
    /// Maximum elites fed into Wave 2 recombination.
    pub max_recombine_elites: usize,
    /// Elite archive capacity (`60..=150` recommended).
    pub archive_capacity: usize,
    /// Jaccard similarity rejection threshold (`0.75` default).
    pub jaccard_threshold: f64,
    /// Initial Simulated Annealing temperature.
    pub sa_t_init: f64,
    /// Minimum Simulated Annealing temperature.
    pub sa_t_min: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Maximum discovered bridges retained per puzzle run.
    pub max_bridges: usize,
    /// Enable value-set triple annealing (`triwalk`) share inside Wave 1.
    pub enable_triwalk: bool,
    /// Enable polynomial min-s-t-cut lineage crossover (`mc_split`) prior to Wave 2.
    pub enable_mc_split: bool,
    /// Fraction of Wave 1 time dedicated to `triwalk` when `enable_triwalk` is set.
    pub triwalk_frac: f64,
    /// Optional external hard wall-clock deadline overriding wave budgets.
    pub deadline: Option<Instant>,
    /// Optional cooperative cancellation signal checked across SA bursts and waves.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for MemeticConfig {
    fn default() -> Self {
        Self {
            lns_time_secs: 0.6,
            recombine_time_secs: 0.4,
            recombine_backend: BackendChoice::Microlp,
            recombine_workers: 2,
            max_recombine_elites: 8,
            archive_capacity: 80,
            jaccard_threshold: 0.75,
            sa_t_init: 0.25,
            sa_t_min: 0.01,
            seed: 2026,
            max_bridges: 256,
            enable_triwalk: true,
            enable_mc_split: true,
            triwalk_frac: 0.35,
            deadline: None,
            cancel: None,
        }
    }
}

/// Telemetry and resulting candidates/bridges from a memetic or LNS burst run.
#[derive(Clone, Debug)]
pub struct MemeticOutcome {
    /// Global best verified candidate observed across all waves.
    pub best: CandidateDag,
    /// `true` when `best` strictly improved over the initial incumbent.
    pub improved: bool,
    /// Top diverse archive snapshots suitable for persistence in `elite_archive`.
    pub elites: Vec<CandidateDag>,
    /// Verified novel bridges harvested across LNS moves.
    pub bridges: Vec<HypergraphBridge>,
    /// Per-operator improvement counts indexed by `op_index(LnsOpKind)`.
    pub op_wins: [usize; 5],
    /// Count of Wave 2 exact recombination strict improvements.
    pub recombine_wins: usize,
    /// Total LNS operator invocations executed.
    pub moves_attempted: usize,
    /// Total LNS moves accepted by Simulated Annealing or improving archive best.
    pub moves_accepted: usize,
}

/// Maps [`LnsOpKind`] to its fixed telemetry array index `0..5`.
#[must_use]
pub const fn op_index(op: LnsOpKind) -> usize {
    match op {
        LnsOpKind::JointConeCut => 0,
        LnsOpKind::HubPerturb => 1,
        LnsOpKind::WindowOrderBeam => 2,
        LnsOpKind::EgraphRewrite => 3,
        LnsOpKind::PruneAndSqueeze => 4,
    }
}

/// Runs a single named LNS operator against `cand` and returns any verified move + harvested bridges.
pub fn run_single_operator(
    puzzle: &Puzzle,
    cand: &CandidateDag,
    op: LnsOpKind,
    scanner: Option<&dyn AffineScanner>,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
) -> crate::ops::LnsMoveOutcome {
    run_single_operator_with(puzzle, cand, op, scanner, rng, ws, false)
}

/// Runs a single named LNS operator, optionally allowing `+1` op uphill proposals.
pub fn run_single_operator_with(
    puzzle: &Puzzle,
    cand: &CandidateDag,
    op: LnsOpKind,
    scanner: Option<&dyn AffineScanner>,
    rng: &mut Xoshiro256PlusPlus,
    ws: &mut LnsWorkspace,
    allow_uphill: bool,
) -> crate::ops::LnsMoveOutcome {
    match op {
        LnsOpKind::JointConeCut => joint_cone_cut_with(puzzle, &cand.dag, rng, ws, allow_uphill),
        LnsOpKind::HubPerturb => {
            hub_perturb_with(puzzle, &cand.dag, scanner, rng, ws, allow_uphill)
        }
        LnsOpKind::WindowOrderBeam => {
            window_order_beam_with(puzzle, &cand.dag, rng, ws, allow_uphill)
        }
        LnsOpKind::EgraphRewrite => egraph_rewrite_with(puzzle, &cand.dag, rng, allow_uphill),
        LnsOpKind::PruneAndSqueeze => prune_and_squeeze(puzzle, &cand.dag),
    }
}

struct BurstResult {
    discovered: Vec<CandidateDag>,
    bridges: Vec<HypergraphBridge>,
    op_wins: [usize; 5],
    attempted: usize,
    accepted: usize,
}

fn run_sa_burst(
    puzzle: &Puzzle,
    start_cand: &CandidateDag,
    scanner: Option<&dyn AffineScanner>,
    deadline: Instant,
    cfg: &MemeticConfig,
    ws: &mut LnsWorkspace,
    polish_only: bool,
) -> BurstResult {
    let seed_mix = slpebble_core::zobrist::splitmix64(
        cfg.seed ^ start_cand.dag.edge_hash ^ u64::from(polish_only),
    );
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed_mix);
    let req_targets = puzzle.required_targets();
    let mut current = start_cand.clone();
    let mut cur_phi = health_potential(&current.dag, current.peak_regs, &req_targets);
    let mut best_local = start_cand.clone();

    let mut discovered = Vec::new();
    let mut bridges = Vec::new();
    let mut op_wins = [0usize; 5];
    let mut attempted = 0usize;
    let mut accepted = 0usize;

    let total_dur = deadline
        .saturating_duration_since(Instant::now())
        .as_secs_f64()
        .max(1e-3);
    let deterministic_seq: &[LnsOpKind] = if polish_only {
        &[
            LnsOpKind::PruneAndSqueeze,
            LnsOpKind::EgraphRewrite,
            LnsOpKind::JointConeCut,
        ]
    } else {
        &[
            LnsOpKind::PruneAndSqueeze,
            LnsOpKind::EgraphRewrite,
            LnsOpKind::JointConeCut,
            LnsOpKind::HubPerturb,
            LnsOpKind::WindowOrderBeam,
        ]
    };

    let mut step = 0usize;
    let cancelled = |cfg: &MemeticConfig| {
        cfg.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    };
    while Instant::now() < deadline && !cancelled(cfg) && step < 48 {
        let op = if step < deterministic_seq.len() {
            deterministic_seq[step]
        } else if polish_only {
            match rng.random_range(0..3) {
                0 => LnsOpKind::JointConeCut,
                1 => LnsOpKind::EgraphRewrite,
                _ => LnsOpKind::PruneAndSqueeze,
            }
        } else {
            let roll: u8 = rng.random_range(0..100);
            if roll < 35 {
                LnsOpKind::JointConeCut
            } else if roll < 58 {
                LnsOpKind::HubPerturb
            } else if roll < 76 {
                LnsOpKind::WindowOrderBeam
            } else if roll < 90 {
                LnsOpKind::EgraphRewrite
            } else {
                LnsOpKind::PruneAndSqueeze
            }
        };
        step += 1;
        attempted += 1;

        let move_out =
            run_single_operator_with(puzzle, &current, op, scanner, &mut rng, ws, !polish_only);
        bridges.extend(move_out.bridges);

        let Some(next_cand) = move_out.candidate else {
            continue;
        };

        let cur_ops = current.program.len();
        let next_ops = next_cand.program.len();
        let next_phi = health_potential(&next_cand.dag, next_cand.peak_regs, &req_targets);

        let rem_frac = deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64()
            / total_dur;
        let progress = (1.0 - rem_frac).clamp(0.0, 1.0);
        let temp =
            (cfg.sa_t_init * (cfg.sa_t_min / cfg.sa_t_init).powf(progress)).max(cfg.sa_t_min);

        let accept = if (next_ops, next_cand.peak_regs, next_cand.dag.bit_sum())
            < (cur_ops, current.peak_regs, current.dag.bit_sum())
        {
            true
        } else if next_ops == cur_ops {
            let dphi = next_phi - cur_phi;
            dphi < 0.0 || rng.random_bool((-dphi / temp).exp().clamp(0.0, 1.0))
        } else {
            let dcost = (next_ops - cur_ops) as f64;
            dcost <= 1.0 && rng.random_bool((-dcost / temp).exp().clamp(0.0, 0.25))
        };

        let beats_best = (next_ops, next_cand.peak_regs, next_cand.dag.bit_sum())
            < (
                best_local.program.len(),
                best_local.peak_regs,
                best_local.dag.bit_sum(),
            );
        if beats_best {
            op_wins[op_index(op)] += 1;
            best_local = next_cand.clone();
        }

        if accept {
            accepted += 1;
            current = next_cand.clone();
            cur_phi = next_phi;
        }
        discovered.push(next_cand);

        // Refresh SA if stuck below zero-cost floor? Keep running within time cap.
        if best_local.program.len() <= puzzle.trivial_lower_bound() {
            break;
        }
    }

    BurstResult {
        discovered,
        bridges,
        op_wins,
        attempted,
        accepted,
    }
}

/// Runs a pure Simulated Annealing LNS burst on a single incumbent without Wave 2 recombination.
#[must_use]
pub fn run_lns_burst(
    puzzle: &Puzzle,
    incumbent: &CandidateDag,
    scanner: Option<&dyn AffineScanner>,
    cfg: &MemeticConfig,
    ws: &mut LnsWorkspace,
) -> MemeticOutcome {
    let mut one_wave = cfg.clone();
    one_wave.recombine_time_secs = 0.0;
    run_memetic(
        puzzle,
        std::slice::from_ref(incumbent),
        &[],
        scanner,
        &one_wave,
        ws,
    )
}

fn record_bridges(
    unique_bridges: &mut Vec<HypergraphBridge>,
    seen_bridge_keys: &mut HashSet<(u8, u64, u64, u64)>,
    max_bridges: usize,
    new_b: Vec<HypergraphBridge>,
) {
    for b in new_b {
        if unique_bridges.len() >= max_bridges {
            break;
        }
        let oc = match b.op {
            slpebble_core::Op::Add => 0,
            slpebble_core::Op::Sub => 1,
            slpebble_core::Op::Mul => 2,
            slpebble_core::Op::Div => 3,
        };
        if seen_bridge_keys.insert((oc, b.left_val, b.right_val, b.result_val)) {
            unique_bridges.push(b);
        }
    }
}

/// Runs the full 3-wave closed-loop memetic solver (`LNS + SA -> Union Hypergraph Recombine -> Polish`).
#[must_use]
pub fn run_memetic(
    puzzle: &Puzzle,
    initial_candidates: &[CandidateDag],
    existing_bridges: &[HypergraphBridge],
    scanner: Option<&dyn AffineScanner>,
    cfg: &MemeticConfig,
    ws: &mut LnsWorkspace,
) -> MemeticOutcome {
    assert!(
        !initial_candidates.is_empty(),
        "run_memetic requires at least one verified candidate"
    );

    let mut archive = EliteArchive::new(puzzle, cfg.archive_capacity, cfg.jaccard_threshold);
    for cand in initial_candidates {
        let _ = archive.insert(cand.clone());
    }

    let initial_best = archive.best().expect("archive non-empty").clone();
    let initial_score = (
        initial_best.program.len(),
        initial_best.peak_regs,
        initial_best.dag.bit_sum(),
    );

    let mut op_wins = [0usize; 5];
    let mut recombine_wins = 0usize;
    let mut moves_attempted = 0usize;
    let mut moves_accepted = 0usize;
    let mut unique_bridges: Vec<HypergraphBridge> = Vec::new();
    let mut seen_bridge_keys: HashSet<(u8, u64, u64, u64)> = HashSet::with_capacity(256);

    if puzzle.required_targets().is_empty() || initial_best.program.is_empty() {
        return MemeticOutcome {
            best: initial_best,
            improved: false,
            elites: archive.snapshot().diverse_subset(8),
            bridges: Vec::new(),
            op_wins,
            recombine_wins,
            moves_attempted,
            moves_accepted,
        };
    }

    let lns_budget = Duration::from_secs_f64(cfg.lns_time_secs.max(0.05));
    let has_wave2 = cfg.recombine_time_secs > 0.0;
    let wave1_dur = if has_wave2 {
        Duration::from_secs_f64((cfg.lns_time_secs * 0.72).max(0.04))
    } else {
        lns_budget
    };
    let polish_dur = if has_wave2 {
        lns_budget.saturating_sub(wave1_dur)
    } else {
        Duration::ZERO
    };

    // Wave 1: SA bursts over immutable snapshots of up to 2 diverse seeds.
    let snap1 = archive.snapshot();
    let seed_indices: Vec<usize> = if snap1.entries.len() >= 2 {
        let mut alt = 1usize;
        let diverse = snap1.diverse_subset(3);
        if diverse.len() >= 2
            && let Some(pos) = snap1
                .entries
                .iter()
                .position(|e| e.cand.dag.edge_hash == diverse[1].dag.edge_hash)
        {
            alt = pos;
        }
        vec![0, alt]
    } else {
        vec![0]
    };

    let is_cancelled = || {
        cfg.cancel
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
            || cfg.deadline.is_some_and(|dl| Instant::now() >= dl)
    };
    let clamp_deadline = |dl: Instant| cfg.deadline.map_or(dl, |ext| dl.min(ext));

    let tw_frac = cfg.triwalk_frac.clamp(0.0, 0.8);
    let run_tw = cfg.enable_triwalk && tw_frac > 0.0 && wave1_dur >= Duration::from_millis(80);
    let sa_dur = if run_tw {
        Duration::from_secs_f64((wave1_dur.as_secs_f64() * (1.0 - tw_frac)).max(0.02))
    } else {
        wave1_dur
    };
    let tw_dur = wave1_dur.saturating_sub(sa_dur);

    let wave1_deadline = clamp_deadline(Instant::now() + sa_dur);
    let per_seed_dur = sa_dur / u32::try_from(seed_indices.len()).unwrap_or(1);
    for &si in &seed_indices {
        let now = Instant::now();
        if now >= wave1_deadline || is_cancelled() {
            break;
        }
        let d = clamp_deadline((now + per_seed_dur).min(wave1_deadline));
        let br = run_sa_burst(puzzle, &snap1.entries[si].cand, scanner, d, cfg, ws, false);
        for (i, w) in br.op_wins.iter().enumerate() {
            op_wins[i] += *w;
        }
        moves_attempted += br.attempted;
        moves_accepted += br.accepted;
        record_bridges(
            &mut unique_bridges,
            &mut seen_bridge_keys,
            cfg.max_bridges,
            br.bridges,
        );
        for c in br.discovered {
            let _ = archive.insert(c);
        }
    }

    if run_tw && !tw_dur.is_zero() && !is_cancelled() {
        let tw_start = archive.best().expect("archive non-empty").clone();
        let tw_cfg = TriwalkConfig {
            time_limit_secs: tw_dur.as_secs_f64(),
            seed: slpebble_core::zobrist::splitmix64(cfg.seed ^ 0x5452_4957),
            deadline: Some(clamp_deadline(Instant::now() + tw_dur)),
            cancel: cfg.cancel.clone(),
            ..TriwalkConfig::default()
        };
        let tw = run_triwalk(puzzle, &tw_start, None, &tw_cfg, ws);
        moves_attempted += tw.steps_attempted;
        moves_accepted += tw.moves_accepted;
        for c in tw.elites {
            let _ = archive.insert(c);
        }
        let _ = archive.insert(tw.best);
    }

    // Min-s-t-cut lineage crossover prior to Wave 2 CP-SAT.
    if cfg.enable_mc_split && archive.len() >= 2 && !is_cancelled() {
        let before_mc_ops = archive.best().map_or(usize::MAX, |b| b.program.len());
        let snap_mc = archive.snapshot();
        let mc_elites = snap_mc.diverse_subset(cfg.max_recombine_elites.max(6));
        for child in mc_split_archive(puzzle, &mc_elites, 6) {
            let child_ops = child.program.len();
            if archive.insert(child) && child_ops < before_mc_ops {
                recombine_wins += 1;
            }
        }
    }

    // Wave 2: Recombine diverse elites + harvested cross-bridges via exact hypergraph solver.
    let mut wave2_won = false;
    let rem_w2_secs = cfg.deadline.map_or(cfg.recombine_time_secs, |dl| {
        cfg.recombine_time_secs
            .min(dl.saturating_duration_since(Instant::now()).as_secs_f64())
    });
    if has_wave2 && archive.len() >= 2 && !is_cancelled() && rem_w2_secs >= 0.05 {
        let before_w2_ops = archive.best().map_or(usize::MAX, |b| b.program.len());
        let snap2 = archive.snapshot();
        let elites = snap2.diverse_subset(cfg.max_recombine_elites);
        let mut combined_bridges =
            Vec::with_capacity(existing_bridges.len() + unique_bridges.len());
        combined_bridges.extend_from_slice(existing_bridges);
        combined_bridges.extend(unique_bridges.iter().cloned());

        let rec_cfg = RecombineConfig {
            backend: cfg.recombine_backend.clone(),
            time_limit_secs: rem_w2_secs,
            num_workers: cfg.recombine_workers.max(1),
            seed: u32::try_from(cfg.seed & 0x7FFF_FFFF).unwrap_or(42),
            ..RecombineConfig::default()
        };
        if let Ok(rec) = recombine_candidates(puzzle, &elites, &combined_bridges, &rec_cfg)
            && rec.improved
        {
            let after_w2_ops = rec.candidate.program.len();
            if archive.insert(rec.candidate) && after_w2_ops < before_w2_ops {
                recombine_wins += 1;
                wave2_won = true;
            }
        }
    }

    // Wave 3: Focused polishing burst on updated incumbent if time remains or Wave 2 improved.
    if has_wave2 && !polish_dur.is_zero() && !is_cancelled() && (wave2_won || archive.len() >= 2) {
        let snap3 = archive.snapshot();
        let best_now = snap3.best().expect("archive non-empty");
        let w3_deadline = clamp_deadline(Instant::now() + polish_dur);
        if best_now.program.len() > puzzle.trivial_lower_bound() && Instant::now() < w3_deadline {
            let br = run_sa_burst(puzzle, best_now, scanner, w3_deadline, cfg, ws, true);
            for (i, w) in br.op_wins.iter().enumerate() {
                op_wins[i] += *w;
            }
            moves_attempted += br.attempted;
            moves_accepted += br.accepted;
            record_bridges(
                &mut unique_bridges,
                &mut seen_bridge_keys,
                cfg.max_bridges,
                br.bridges,
            );
            for c in br.discovered {
                let _ = archive.insert(c);
            }
        }
    }

    let final_best = archive.best().expect("archive non-empty").clone();
    let final_score = (
        final_best.program.len(),
        final_best.peak_regs,
        final_best.dag.bit_sum(),
    );

    MemeticOutcome {
        best: final_best,
        improved: final_score < initial_score,
        elites: archive
            .snapshot()
            .diverse_subset(cfg.max_recombine_elites.max(6)),
        bridges: unique_bridges,
        op_wins,
        recombine_wins,
        moves_attempted,
        moves_accepted,
    }
}
