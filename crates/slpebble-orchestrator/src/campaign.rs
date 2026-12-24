//! Layer 4 3-queue heterogeneous campaign dispatcher, single SQLite WAL writer, telemetry, and atomic rolling export.

use std::collections::{BTreeMap, HashSet};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use crossbeam_channel::{RecvTimeoutError, bounded, unbounded};
use hashbrown::HashMap;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Serialize;
use slpebble_construct::{
    ConstructConfig, ConstructWorkspace, compact_entropy_pool, construct_portfolio_with,
};
use slpebble_core::{CandidateDag, Op, Puzzle, checked_apply};
use slpebble_cpsat::{BackendChoice, RecombineConfig, recombine_candidates};
use slpebble_lns::{
    LnsOpKind, LnsWorkspace, MAX_MITM_POOL, MemeticConfig, compute_cone_costs, hub_perturb_with,
    materialize_from_scratch, run_memetic, run_single_operator,
};
use slpebble_mitm_cpu::{AffineFilter, AffineScanner, FrontierScratch, PathStep, build_frontiers};
use slpebble_mitm_gpu::{CpuAffineScanner, select_hot_f3_entries};
use slpebble_pebble::{DEFAULT_BEAM_WIDTH, PebbleResult, schedule_tier1b};
use slpebble_store::{BanditArmRow, HypergraphBridge, Store};
use tracing::{info, warn};

use crate::bandit::{
    ArmKind, ArmState, OPERATOR_VERSION, PuzzlePrecond, QueueKind, canonical_edge_key,
    check_precondition, record_dag_edge_origins, split_delayed_credit,
};
use crate::bounds::{PuzzleFeatures, compute_hard_lb};
use crate::calibrate::{CalibrationArtifact, calibrate_store};
use crate::{DeferredElite, load_candidates_with_deferred};

const MAX_EDGE_ORIGINS_PER_PUZZLE: usize = 2_048;
static STAGING_EXPORT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Configuration governing the continuous 3-queue adaptive campaign runner.
#[derive(Clone, Debug)]
pub struct CampaignConfig {
    /// Run over the `practice_puzzles` partition when `true`, scored partition when `false`.
    pub practice: bool,
    /// Total campaign wall-clock budget in seconds.
    pub duration_secs: f64,
    /// Worker count assigned to the `FastCpu` LNS/reseed queue.
    pub fast_workers: usize,
    /// Worker count assigned to the `HeavyCpu` exact CP-SAT / memetic queue.
    pub heavy_workers: usize,
    /// Worker count assigned to the `Gpu` (`AffineScan`) queue (`0` disables queue).
    pub gpu_workers: usize,
    /// Internal threads allocated per CP-SAT recombination call.
    pub solver_workers: usize,
    /// Exact solver backend used by `Recombine` and `MemeticBurst`.
    pub backend: BackendChoice,
    /// Maximum elites loaded per `HeavyCpu` recombination job.
    pub max_elites: usize,
    /// Prefer `--features cuda` hardware scanner on the GPU queue when compiled.
    pub use_cuda: bool,
    /// Deterministic PRNG seed for Thompson Sampling and LNS perturbation.
    pub seed: u64,
    /// Novelty reheating amplitude `theta_fresh`.
    pub theta_fresh: f64,
    /// Novelty reheating decay time constant `tau_fresh` (in puzzle quanta).
    pub tau_fresh: f64,
    /// Trigger an atomic rolling CSV export whenever this many net instructions are saved
    /// (used only when `export_interval_secs <= 0.0`).
    pub export_every_saved: usize,
    /// Background timer interval in seconds for read-only WAL verified exports (`<= 0.0` falls back
    /// to threshold mode using `export_every_saved`).
    pub export_interval_secs: f64,
    /// Optional puzzles CSV path enabling external verifier checks on rolling exports.
    pub puzzles_csv: Option<PathBuf>,
    /// Target path for rolling verified `submission.csv` output.
    pub export_path: Option<PathBuf>,
    /// Standalone Rust verifier binary path (`slpebble-verify`).
    pub verify_bin: Option<PathBuf>,
    /// Project-local Python interpreter path (`.venv/bin/python`).
    pub verify_python: Option<PathBuf>,
    /// Pure-Python submission verifier script (`scripts/verify_submission.py`).
    pub verify_script: Option<PathBuf>,
    /// Optional sentinel path; creating this file triggers graceful drain and checkpoint.
    pub stop_file: Option<PathBuf>,
    /// Optional JSON snapshot file updated periodically and on shutdown.
    pub telemetry_path: Option<PathBuf>,
}

impl Default for CampaignConfig {
    fn default() -> Self {
        Self {
            practice: false,
            duration_secs: 600.0,
            fast_workers: 6,
            heavy_workers: 2,
            gpu_workers: 1,
            solver_workers: 2,
            backend: BackendChoice::Microlp,
            max_elites: 10,
            use_cuda: false,
            seed: 2026,
            theta_fresh: 0.45,
            tau_fresh: 8.0,
            export_every_saved: 5,
            export_interval_secs: 120.0,
            puzzles_csv: None,
            export_path: None,
            verify_bin: None,
            verify_python: None,
            verify_script: None,
            stop_file: None,
            telemetry_path: None,
        }
    }
}

/// JSON-serializable operational telemetry snapshot emitted during and after a campaign.
#[derive(Clone, Debug, Serialize)]
pub struct CampaignTelemetry {
    pub elapsed_sec: f64,
    pub total_ops: usize,
    pub initial_total_ops: usize,
    pub ops_saved: usize,
    pub total_hard_lb: usize,
    pub total_ach_floor: f64,
    pub jobs_completed: usize,
    pub jobs_improved: usize,
    pub elites_added: usize,
    pub bridges_added: usize,
    pub exports_completed: usize,
    pub cuda_active: bool,
    pub queue_jobs: BTreeMap<String, usize>,
    pub arm_jobs: BTreeMap<String, usize>,
    pub arm_wins: BTreeMap<String, usize>,
    pub arm_credit_sum: BTreeMap<String, f64>,
}

/// Final summary returned when [`run_campaign`] drains cleanly.
#[derive(Clone, Debug)]
pub struct CampaignSummary {
    pub puzzles: usize,
    pub initial_total_ops: usize,
    pub final_total_ops: usize,
    pub ops_saved: usize,
    pub total_hard_lb: usize,
    pub total_ach_floor: f64,
    pub jobs_completed: usize,
    pub jobs_improved: usize,
    pub elites_added: usize,
    pub bridges_added: usize,
    pub exports_completed: usize,
    pub cuda_active: bool,
    pub elapsed_sec: f64,
}

struct PuzzleRuntime {
    puzzle: Puzzle,
    hard_lb: usize,
    ach_floor: f64,
    bkp_ops: usize,
    peak_regs: u8,
    elite_count: usize,
    bridge_count: usize,
    is_tiny: bool,
    has_novel_since_recombine: bool,
    puzzle_clock: f64,
    arms: [ArmState; ArmKind::COUNT],
    in_flight: bool,
    edge_origins: HashMap<(Op, u64, u64, u64), ArmKind>,
}

struct WorkerJob {
    puzzle_idx: usize,
    arm: ArmKind,
    seed: u64,
    deadline: Instant,
    puzzle: Puzzle,
    candidates: Vec<CandidateDag>,
    deferred_elites: Vec<DeferredElite>,
    bridges: Vec<HypergraphBridge>,
}

struct WorkerResult {
    puzzle_idx: usize,
    arm: ArmKind,
    cost_quanta: f64,
    best_cand: Option<CandidateDag>,
    extra_elites: Vec<CandidateDag>,
    bridges: Vec<HypergraphBridge>,
    cancelled: bool,
}

const fn queue_idx(q: QueueKind) -> usize {
    match q {
        QueueKind::FastCpu => 0,
        QueueKind::HeavyCpu => 1,
        QueueKind::Gpu => 2,
    }
}

fn queue_name(q: QueueKind) -> &'static str {
    match q {
        QueueKind::FastCpu => "fast_cpu",
        QueueKind::HeavyCpu => "heavy_cpu",
        QueueKind::Gpu => "gpu",
    }
}

fn load_fingerprint_meta(
    store: &Store,
    is_practice: bool,
) -> Result<(HashMap<String, String>, HashMap<String, bool>)> {
    let mut class_map = HashMap::new();
    let mut tiny_map = HashMap::new();
    let mut stmt = store
        .connection()
        .prepare("SELECT id, family, fingerprint_json FROM puzzles WHERE is_practice = ?1")?;
    let rows = stmt.query_map([i64::from(is_practice)], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<String>>(1)?,
            r.get::<_, Option<String>>(2)?,
        ))
    })?;
    for row in rows {
        let (id, fam_opt, fp_opt) = row?;
        let mut class_str = fam_opt.unwrap_or_else(|| "mixed".to_owned());
        let mut is_tiny = class_str == "tiny";
        if let Some(fp_json) = fp_opt
            && let Ok(fp) = serde_json::from_str::<PuzzleFeatures>(&fp_json)
        {
            if !is_practice {
                class_str = fp.class_tag;
            }
            is_tiny = fp.is_tiny || class_str == "tiny";
        }
        class_map.insert(id.clone(), class_str);
        tiny_map.insert(id, is_tiny);
    }
    Ok((class_map, tiny_map))
}

fn build_scanner(use_cuda: bool) -> (Arc<dyn AffineScanner + Send + Sync>, bool) {
    #[cfg(feature = "cuda")]
    if use_cuda {
        match slpebble_mitm_gpu::CudaAffineScanner::try_new(0) {
            Ok(sc) => {
                info!("CUDA device 0 initialized for GPU affine cofactor queue");
                return (Arc::new(sc), true);
            }
            Err(err) => {
                warn!("CUDA initialization unavailable ({err}); falling back to CpuAffineScanner");
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    if use_cuda {
        warn!("built without `--features cuda`; running GPU queue via CpuAffineScanner");
    }
    (Arc::new(CpuAffineScanner::default()), false)
}

fn cancelled_worker_result(job: &WorkerJob) -> WorkerResult {
    WorkerResult {
        puzzle_idx: job.puzzle_idx,
        arm: job.arm,
        cost_quanta: 0.0,
        best_cand: None,
        extra_elites: Vec::new(),
        bridges: Vec::new(),
        cancelled: true,
    }
}

fn hydrate_deferred_elites(
    puzzle: &Puzzle,
    deferred: &[DeferredElite],
    candidates: &mut Vec<CandidateDag>,
    deadline: Instant,
    cancel: &AtomicBool,
) {
    if deferred.is_empty() {
        return;
    }
    let mut added = false;
    for (dag, _prev_peak, provenance) in deferred {
        if cancel.load(Ordering::Acquire) || Instant::now() >= deadline {
            break;
        }
        if let Ok(PebbleResult::Feasible { program, peak_regs }) =
            schedule_tier1b(puzzle, dag, DEFAULT_BEAM_WIDTH)
            && !candidates
                .iter()
                .any(|c| c.dag.edge_hash == dag.edge_hash && c.dag.op_count() == dag.op_count())
        {
            candidates.push(CandidateDag {
                dag: dag.clone(),
                program,
                peak_regs,
                provenance: provenance.clone(),
                discovery_cost_sec: 0.0,
            });
            added = true;
        }
    }
    if added {
        candidates.sort_unstable_by_key(|c| (c.program.len(), c.peak_regs, c.dag.bit_sum()));
    }
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

fn coprime_stride(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    for &s in &[7usize, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 1] {
        if gcd_usize(s, n) == 1 {
            return s;
        }
    }
    1
}

fn execute_fast_job(
    job: &WorkerJob,
    scanner: &dyn AffineScanner,
    construct_ws: &mut ConstructWorkspace,
    lns_ws: &mut LnsWorkspace,
    cancel: &AtomicBool,
) -> WorkerResult {
    if cancel.load(Ordering::Acquire) || Instant::now() >= job.deadline {
        return cancelled_worker_result(job);
    }
    let start = Instant::now();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(job.seed);

    if job.arm == ArmKind::ConstructReseed {
        let ccfg = ConstructConfig {
            tiny_max_nodes: 300_000,
            enable_cross_family_portfolio: true,
            seed: job.seed | 1,
            beam_restarts: 1,
        };
        let out = construct_portfolio_with(&job.puzzle, Some(scanner), &ccfg, construct_ws);
        let best_cand = out.candidates.first().cloned();
        let extra_elites = out.candidates.into_iter().take(4).collect();
        return WorkerResult {
            puzzle_idx: job.puzzle_idx,
            arm: job.arm,
            cost_quanta: (start.elapsed().as_secs_f64() / 0.5).clamp(0.25, 4.0),
            best_cand,
            extra_elites,
            bridges: Vec::new(),
            cancelled: false,
        };
    }

    let mut candidates = job.candidates.clone();
    hydrate_deferred_elites(
        &job.puzzle,
        &job.deferred_elites,
        &mut candidates,
        job.deadline,
        cancel,
    );

    let op = match job.arm {
        ArmKind::LnsHub => LnsOpKind::HubPerturb,
        ArmKind::LnsWindow => LnsOpKind::WindowOrderBeam,
        ArmKind::LnsEgraph => LnsOpKind::EgraphRewrite,
        ArmKind::LnsPrune => LnsOpKind::PruneAndSqueeze,
        _ => LnsOpKind::JointConeCut,
    };

    let mut best_cand: Option<CandidateDag> = None;
    let mut extra_elites = Vec::new();
    let mut bridges = Vec::new();
    let mut seen_hashes = HashSet::new();

    'outer: for cand in candidates.iter().take(3) {
        let trials = if op == LnsOpKind::PruneAndSqueeze {
            1
        } else {
            3
        };
        for _ in 0..trials {
            if cancel.load(Ordering::Acquire) || Instant::now() >= job.deadline {
                break 'outer;
            }
            let mv = run_single_operator(&job.puzzle, cand, op, Some(scanner), &mut rng, lns_ws);
            bridges.extend(mv.bridges);
            if let Some(mut next_cand) = mv.candidate {
                job.arm.as_str().clone_into(&mut next_cand.provenance);
                if seen_hashes.insert(next_cand.dag.edge_hash) {
                    let is_better = best_cand.as_ref().is_none_or(|b| {
                        (next_cand.program.len(), next_cand.peak_regs)
                            < (b.program.len(), b.peak_regs)
                    });
                    if is_better {
                        best_cand = Some(next_cand.clone());
                    }
                    if next_cand.program.len() <= cand.program.len() + 2 {
                        extra_elites.push(next_cand);
                    }
                }
            }
        }
    }

    WorkerResult {
        puzzle_idx: job.puzzle_idx,
        arm: job.arm,
        cost_quanta: (start.elapsed().as_secs_f64() / 0.25).clamp(0.15, 3.0),
        best_cand,
        extra_elites,
        bridges,
        cancelled: false,
    }
}

fn execute_heavy_job(
    job: &WorkerJob,
    backend: &BackendChoice,
    solver_workers: usize,
    max_elites: usize,
    scanner: &dyn AffineScanner,
    lns_ws: &mut LnsWorkspace,
    cancel: &Arc<AtomicBool>,
) -> WorkerResult {
    if cancel.load(Ordering::Acquire) || Instant::now() >= job.deadline {
        return cancelled_worker_result(job);
    }
    let start = Instant::now();
    let mut candidates = job.candidates.clone();
    hydrate_deferred_elites(
        &job.puzzle,
        &job.deferred_elites,
        &mut candidates,
        job.deadline,
        cancel.as_ref(),
    );

    if job.arm == ArmKind::Recombine {
        let rem_secs = job
            .deadline
            .saturating_duration_since(Instant::now())
            .as_secs_f64();
        let best_cand = if rem_secs >= 0.05 && !candidates.is_empty() {
            let rcfg = RecombineConfig {
                backend: backend.clone(),
                time_limit_secs: rem_secs.min(1.2),
                num_workers: solver_workers.max(1),
                seed: (job.seed & 0x7FFF_FFFF) as u32,
                ..RecombineConfig::default()
            };
            if let Ok(out) = recombine_candidates(&job.puzzle, &candidates, &job.bridges, &rcfg)
                && out.improved
            {
                let mut c = out.candidate;
                ArmKind::Recombine.as_str().clone_into(&mut c.provenance);
                Some(c)
            } else {
                None
            }
        } else {
            None
        };
        let extra = best_cand.iter().cloned().collect();
        return WorkerResult {
            puzzle_idx: job.puzzle_idx,
            arm: job.arm,
            cost_quanta: (start.elapsed().as_secs_f64() / 0.6).clamp(0.4, 5.0),
            best_cand,
            extra_elites: extra,
            bridges: Vec::new(),
            cancelled: false,
        };
    }

    if candidates.is_empty() {
        return WorkerResult {
            puzzle_idx: job.puzzle_idx,
            arm: job.arm,
            cost_quanta: 0.25,
            best_cand: None,
            extra_elites: Vec::new(),
            bridges: Vec::new(),
            cancelled: false,
        };
    }
    let rem_secs = job
        .deadline
        .saturating_duration_since(Instant::now())
        .as_secs_f64();
    if rem_secs < 0.04 {
        return cancelled_worker_result(job);
    }
    let lns_secs = (rem_secs * 0.56).min(0.45);
    let recombine_secs = (rem_secs - lns_secs).clamp(0.0, 0.35);
    let mcfg = MemeticConfig {
        lns_time_secs: lns_secs,
        recombine_time_secs: recombine_secs,
        recombine_backend: backend.clone(),
        recombine_workers: solver_workers.max(1),
        max_recombine_elites: max_elites.max(2),
        seed: job.seed,
        deadline: Some(job.deadline),
        cancel: Some(Arc::clone(cancel)),
        ..MemeticConfig::default()
    };
    let out = run_memetic(
        &job.puzzle,
        &candidates,
        &job.bridges,
        Some(scanner),
        &mcfg,
        lns_ws,
    );
    let best_cand = out.improved.then(|| {
        let mut best = out.best;
        ArmKind::MemeticBurst
            .as_str()
            .clone_into(&mut best.provenance);
        best
    });
    WorkerResult {
        puzzle_idx: job.puzzle_idx,
        arm: job.arm,
        cost_quanta: (start.elapsed().as_secs_f64() / 0.6).clamp(0.4, 5.0),
        best_cand,
        extra_elites: out.elites,
        bridges: out.bridges,
        cancelled: false,
    }
}

fn push_step_bridges(steps: &[PathStep], value_limit: u64, bridges: &mut Vec<HypergraphBridge>) {
    for step in steps {
        if checked_apply(step.op, step.left, step.right, value_limit) == Some(step.out) {
            bridges.push(HypergraphBridge {
                op: step.op,
                left_val: step.left,
                right_val: step.right,
                result_val: step.out,
                provenance: "affine_scan".to_owned(),
            });
        }
    }
}

fn execute_gpu_job(
    job: &WorkerJob,
    scanner: &dyn AffineScanner,
    scratch: &mut FrontierScratch,
    lns_ws: &mut LnsWorkspace,
    cancel: &AtomicBool,
) -> WorkerResult {
    if cancel.load(Ordering::Acquire) || Instant::now() >= job.deadline {
        return cancelled_worker_result(job);
    }
    let start = Instant::now();
    let mut bridges = Vec::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(job.seed);
    let req = job.puzzle.required_targets();

    let mut candidates = job.candidates.clone();
    if candidates.is_empty() {
        hydrate_deferred_elites(
            &job.puzzle,
            &job.deferred_elites,
            &mut candidates,
            job.deadline,
            cancel,
        );
    }
    let Some(inc) = candidates.first() else {
        return WorkerResult {
            puzzle_idx: job.puzzle_idx,
            arm: job.arm,
            cost_quanta: 0.2,
            best_cand: None,
            extra_elites: Vec::new(),
            bridges,
            cancelled: false,
        };
    };

    let raw_pool: Vec<u64> = inc.dag.nodes.iter().map(|n| n.val).collect();
    let pool = compact_entropy_pool(&raw_pool, job.puzzle.value_limit, MAX_MITM_POOL);

    build_frontiers(&pool, job.puzzle.value_limit, scratch);
    let f2_vals: Vec<u64> = scratch.f2.iter().take(65_536).map(|e| e.val).collect();
    let hot_entries =
        select_hot_f3_entries(&pool, &scratch.f1, &scratch.f2, job.puzzle.value_limit, 128);
    let u_cands: Vec<u64> = hot_entries.iter().map(|e| e.val).collect();
    let u_steps_map: HashMap<u64, &[PathStep]> = hot_entries
        .iter()
        .map(|e| (e.val, e.steps.as_slice()))
        .collect();
    let w_total = pool.len() + scratch.f1.len() + scratch.f2.len();
    let w_allowed_buf: Option<Vec<u64>> = (w_total <= 262_144).then(|| {
        let mut buf = Vec::with_capacity(w_total);
        buf.extend_from_slice(&pool);
        buf.extend(scratch.f1.iter().map(|e| e.val));
        buf.extend(scratch.f2.iter().map(|e| e.val));
        buf
    });
    let filter = AffineFilter {
        max_w_bits: None,
        w_allowed: w_allowed_buf.as_deref(),
    };
    let hits = scanner.scan_affine_filtered(
        &u_cands,
        &f2_vals,
        &req,
        job.puzzle.value_limit,
        16,
        &filter,
    );
    let pool_set: HashSet<u64> = pool.iter().copied().collect();
    let mut v_steps = Vec::with_capacity(4);
    let mut w_steps = Vec::with_capacity(4);

    for h in hits {
        let Some(&t) = req.get(usize::from(h.target_idx)) else {
            continue;
        };
        let Some(prod) = checked_apply(Op::Mul, h.u_val, h.v_val, job.puzzle.value_limit) else {
            continue;
        };
        v_steps.clear();
        if !materialize_from_scratch(scratch, h.v_val, &mut v_steps) {
            continue;
        }
        let u_steps = u_steps_map.get(&h.u_val).copied().unwrap_or(&[]);
        if h.exact_div {
            if prod != t {
                continue;
            }
            push_step_bridges(u_steps, job.puzzle.value_limit, &mut bridges);
            push_step_bridges(&v_steps, job.puzzle.value_limit, &mut bridges);
            bridges.push(HypergraphBridge {
                op: Op::Mul,
                left_val: h.u_val,
                right_val: h.v_val,
                result_val: prod,
                provenance: "affine_scan".to_owned(),
            });
            continue;
        }
        if h.w_val == 0 {
            continue;
        }
        let tail_op = if h.add_w { Op::Add } else { Op::Sub };
        if checked_apply(tail_op, prod, h.w_val, job.puzzle.value_limit) != Some(t) {
            continue;
        }
        w_steps.clear();
        let w_ok =
            pool_set.contains(&h.w_val) || materialize_from_scratch(scratch, h.w_val, &mut w_steps);
        if !w_ok {
            continue;
        }
        push_step_bridges(u_steps, job.puzzle.value_limit, &mut bridges);
        push_step_bridges(&v_steps, job.puzzle.value_limit, &mut bridges);
        push_step_bridges(&w_steps, job.puzzle.value_limit, &mut bridges);
        bridges.push(HypergraphBridge {
            op: Op::Mul,
            left_val: h.u_val,
            right_val: h.v_val,
            result_val: prod,
            provenance: "affine_scan".to_owned(),
        });
        bridges.push(HypergraphBridge {
            op: tail_op,
            left_val: prod,
            right_val: h.w_val,
            result_val: t,
            provenance: "affine_scan".to_owned(),
        });
    }

    let best_cand = if !cancel.load(Ordering::Acquire) && Instant::now() < job.deadline {
        let mv = hub_perturb_with(
            &job.puzzle,
            &inc.dag,
            Some(scanner),
            &mut rng,
            lns_ws,
            false,
        );
        bridges.extend(mv.bridges);
        mv.candidate.map(|mut c| {
            ArmKind::AffineScan.as_str().clone_into(&mut c.provenance);
            c
        })
    } else {
        None
    };
    let extra = best_cand.iter().cloned().collect();

    WorkerResult {
        puzzle_idx: job.puzzle_idx,
        arm: job.arm,
        cost_quanta: (start.elapsed().as_secs_f64() / 0.25).clamp(0.15, 3.0),
        best_cand,
        extra_elites: extra,
        bridges,
        cancelled: false,
    }
}

struct StagingFileGuard {
    path: PathBuf,
    keep: bool,
}

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if !self.keep {
            let _ = fs::remove_file(&self.path);
        }
    }
}

struct StopExportGuard(Arc<(Mutex<bool>, Condvar)>);

impl Drop for StopExportGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        if let Ok(mut stopped) = lock.lock() {
            *stopped = true;
            cvar.notify_all();
        }
    }
}

fn verified_atomic_export(store: &Store, out_path: &Path, cfg: &CampaignConfig) -> Result<usize> {
    let mut staging_os = OsString::from(out_path.as_os_str());
    let seq = STAGING_EXPORT_SEQ.fetch_add(1, Ordering::Relaxed);
    staging_os.push(format!(".staging.{}.{}.csv", std::process::id(), seq));
    let staging = PathBuf::from(staging_os);
    let mut guard = StagingFileGuard {
        path: staging.clone(),
        keep: false,
    };

    let exp = store.export_submission_csv(&staging, cfg.practice)?;

    if let Some(ref vbin) = cfg.verify_bin {
        if let Some(ref puzzles_csv) = cfg.puzzles_csv {
            let mut cmd = Command::new(vbin);
            cmd.arg("--puzzles")
                .arg(puzzles_csv)
                .arg("--submission")
                .arg(&staging);
            if cfg.practice {
                cmd.arg("--allow-subset");
            }
            let status = cmd
                .status()
                .with_context(|| format!("execute verifier {}", vbin.display()))?;
            if !status.success() {
                bail!(
                    "rolling submission verification failed via {} (exit {status})",
                    vbin.display()
                );
            }
        } else {
            warn!("verify_bin set without puzzles_csv; skipping external Rust verify");
        }
    }

    if let (Some(py), Some(script)) = (&cfg.verify_python, &cfg.verify_script) {
        if let Some(ref puzzles_csv) = cfg.puzzles_csv {
            let mut cmd = Command::new(py);
            cmd.arg(script).arg(puzzles_csv).arg(&staging);
            if cfg.practice {
                cmd.arg("--allow-subset");
            }
            let status = cmd
                .status()
                .with_context(|| format!("execute python verifier {}", script.display()))?;
            if !status.success() {
                bail!(
                    "rolling submission verification failed via {} (exit {status})",
                    script.display()
                );
            }
        } else {
            warn!(
                "verify_python/verify_script set without puzzles_csv; skipping external Python verify"
            );
        }
    }

    fs::rename(&staging, out_path)?;
    guard.keep = true;
    Ok(exp.total_ops)
}

fn write_telemetry_json(path: &Path, tel: &CampaignTelemetry) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    if let Ok(json) = serde_json::to_string_pretty(tel)
        && fs::write(&tmp, json).is_ok()
    {
        let _ = fs::rename(&tmp, path);
    }
}

/// Runs calibration if any puzzles lack `ach_floor`, launches the 3-queue Thompson Sampling
/// fleet over `db_path`, persists improvements and bandit posteriors through a single WAL writer,
/// performs verified rolling CSV exports, and exits cleanly at deadline or stop-file signal.
pub fn run_campaign(db_path: &Path, cfg: &CampaignConfig) -> Result<CampaignSummary> {
    let start = Instant::now();
    let deadline = start + Duration::from_secs_f64(cfg.duration_secs.max(0.5));

    let pre_store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;
    let bounds = pre_store.load_puzzle_bounds(Some(cfg.practice))?;
    let missing_bounds = bounds.iter().any(|(_, _, ach)| ach.is_none());
    drop(pre_store);

    let artifact: CalibrationArtifact = if missing_bounds {
        info!("missing ach_floor detected; running within-family calibration first");
        calibrate_store(db_path, None, cfg.fast_workers.max(1))?.artifact
    } else {
        let store = Store::open(db_path)?;
        let practice = store.load_practice_puzzles()?;
        let bkp_rows = store.load_bkp_op_counts(Some(true))?;
        let bkp_map: HashMap<String, (usize, String)> = bkp_rows
            .into_iter()
            .map(|(id, ops, _peak, prov)| (id, (ops, prov)))
            .collect();
        let mut cal_rows = Vec::with_capacity(practice.len());
        for pp in practice {
            if let Some((obs, prov)) = bkp_map.get(&pp.puzzle.id) {
                let profile = slpebble_construct::analyze_puzzle(&pp.puzzle);
                let mut features = crate::bounds::extract_features(&pp.puzzle, &profile);
                pp.family.as_str().clone_into(&mut features.class_tag);
                cal_rows.push(crate::calibrate::CalibrateRow {
                    family: pp.family.as_str().to_owned(),
                    features,
                    hard_lb: compute_hard_lb(&pp.puzzle, pp.lower_bound),
                    observed_ops: *obs,
                    provenance: prov.clone(),
                });
            }
        }
        crate::calibrate::fit_within_family_artifact(&cal_rows, 0.10)
    };

    let mut store =
        Store::open(db_path).with_context(|| format!("open db {}", db_path.display()))?;
    let puzzles_raw = store.load_puzzles(Some(cfg.practice))?;
    let bounds_vec = store.load_puzzle_bounds(Some(cfg.practice))?;
    let elite_counts = store.count_elites(Some(cfg.practice))?;
    let bridge_counts = store.count_bridges(Some(cfg.practice))?;
    let bkp_rows = store.load_bkp_op_counts(Some(cfg.practice))?;
    let existing_bandit = store.load_bandit_stats(Some(cfg.practice))?;
    let (class_map, tiny_map) = load_fingerprint_meta(&store, cfg.practice)?;

    let bounds_map: HashMap<String, (usize, Option<f64>)> = bounds_vec
        .into_iter()
        .map(|(id, lb, ach)| (id, (lb, ach)))
        .collect();
    let elite_map: HashMap<String, usize> = elite_counts.into_iter().collect();
    let bridge_map: HashMap<String, usize> = bridge_counts.into_iter().collect();
    let bkp_map: HashMap<String, (usize, u8)> = bkp_rows
        .into_iter()
        .map(|(id, ops, pk, _prov)| (id, (ops, pk)))
        .collect();
    let mut bandit_map: HashMap<(String, String), BanditArmRow> = existing_bandit
        .into_iter()
        .map(|r| ((r.puzzle_id.clone(), r.arm.clone()), r))
        .collect();

    let mut runtimes = Vec::with_capacity(puzzles_raw.len());
    let mut initial_total_ops = 0usize;
    let mut total_hard_lb = 0usize;
    let mut total_ach_floor = 0.0f64;

    for (puzzle, raw_lb) in puzzles_raw {
        let (stored_lb, ach_opt) = bounds_map
            .get(&puzzle.id)
            .copied()
            .unwrap_or((raw_lb, None));
        let hard_lb = compute_hard_lb(&puzzle, stored_lb);
        let ach_floor = ach_opt.unwrap_or(hard_lb as f64).max(hard_lb as f64);
        let (bkp_ops, peak_regs) = bkp_map.get(&puzzle.id).copied().unwrap_or((usize::MAX, 48));
        if bkp_ops != usize::MAX {
            initial_total_ops += bkp_ops;
        }
        total_hard_lb += hard_lb;
        total_ach_floor += ach_floor;

        let elite_count = elite_map.get(&puzzle.id).copied().unwrap_or(0);
        let bridge_count = bridge_map.get(&puzzle.id).copied().unwrap_or(0);
        let class_tag = class_map.get(&puzzle.id).map_or("mixed", String::as_str);
        let is_tiny = tiny_map.get(&puzzle.id).copied().unwrap_or(false);
        let fam_priors = artifact.operator_priors.get(class_tag);

        let mut arms = [ArmState::new_prior(0.3, 1.0); ArmKind::COUNT];
        let mut puzzle_clock = 0.0f64;
        for arm in ArmKind::ALL {
            let prior_alpha = fam_priors
                .and_then(|m| m.get(arm.as_str()).copied())
                .unwrap_or(0.4);
            let beta_0 = arm.default_beta0();
            let state = bandit_map
                .remove(&(puzzle.id.clone(), arm.as_str().to_owned()))
                .map_or_else(
                    || ArmState::new_prior(prior_alpha, beta_0),
                    |row| ArmState::from_row(&row, OPERATOR_VERSION),
                );
            puzzle_clock = puzzle_clock.max(state.last_spent_quanta);
            arms[arm.index()] = state;
        }

        runtimes.push(PuzzleRuntime {
            puzzle,
            hard_lb,
            ach_floor,
            bkp_ops,
            peak_regs,
            elite_count,
            bridge_count,
            is_tiny,
            has_novel_since_recombine: elite_count >= 2,
            puzzle_clock,
            arms,
            in_flight: false,
            edge_origins: HashMap::new(),
        });
    }

    if runtimes.is_empty() {
        bail!("no puzzles registered in store for partition");
    }

    let (scanner, cuda_active) = build_scanner(cfg.use_cuda);
    let fast_n = cfg.fast_workers.max(1);
    let heavy_n = cfg.heavy_workers;
    let gpu_n = cfg.gpu_workers;

    let (fast_tx, fast_rx) = bounded::<WorkerJob>(fast_n * 2);
    let (heavy_tx, heavy_rx) = bounded::<WorkerJob>(heavy_n.max(1) * 2);
    let (gpu_tx, gpu_rx) = bounded::<WorkerJob>(gpu_n.max(1) * 2);
    let (res_tx, res_rx) = unbounded::<WorkerResult>();

    let mut current_total_ops = initial_total_ops;
    let mut jobs_completed = 0usize;
    let mut jobs_improved = 0usize;
    let mut elites_added = 0usize;
    let mut bridges_added = 0usize;
    let mut exports_completed = 0usize;
    let mut saved_since_export = 0usize;
    let mut queue_jobs_arr = [0usize; 3];
    let mut arm_jobs_arr = [0usize; ArmKind::COUNT];
    let mut arm_wins_arr = [0usize; ArmKind::COUNT];
    let mut arm_credit_arr = [0.0f64; ArmKind::COUNT];

    let cancel = Arc::new(AtomicBool::new(false));
    let use_bg_export = cfg.export_path.is_some() && cfg.export_interval_secs > 0.0;
    let saved_ops_atomic = Arc::new(AtomicUsize::new(0));
    let last_exported_ops = Arc::new(AtomicUsize::new(0));
    let exports_done_atomic = Arc::new(AtomicUsize::new(0));
    let export_stop = Arc::new((Mutex::new(false), Condvar::new()));

    info!(
        puzzles = runtimes.len(),
        initial_total_ops,
        total_hard_lb,
        total_ach_floor,
        fast_n,
        heavy_n,
        gpu_n,
        cuda_active,
        export_interval_secs = cfg.export_interval_secs,
        "starting 3-queue Thompson campaign"
    );

    std::thread::scope(|scope| -> Result<()> {
        let _export_stop_guard = StopExportGuard(Arc::clone(&export_stop));
        if use_bg_export && let Some(ref exp_path) = cfg.export_path {
            let stop_pair = Arc::clone(&export_stop);
            let saved_ctr = Arc::clone(&saved_ops_atomic);
            let last_exp = Arc::clone(&last_exported_ops);
            let exp_ctr = Arc::clone(&exports_done_atomic);
            let exp_out = exp_path.clone();
            let interval = Duration::from_secs_f64(cfg.export_interval_secs.max(0.5));
            scope.spawn(move || {
                let (lock, cvar) = &*stop_pair;
                let Ok(mut stopped) = lock.lock() else {
                    return;
                };
                while !*stopped {
                    let (new_guard, _timed) = match cvar.wait_timeout(stopped, interval) {
                        Ok(res) => res,
                        Err(e) => e.into_inner(),
                    };
                    stopped = new_guard;
                    if *stopped {
                        break;
                    }
                    let cur = saved_ctr.load(Ordering::Acquire);
                    let prev = last_exp.load(Ordering::Acquire);
                    if cur > prev || !exp_out.exists() {
                        drop(stopped);
                        match Store::open_readonly(db_path)
                            .map_err(anyhow::Error::from)
                            .and_then(|ro_store| verified_atomic_export(&ro_store, &exp_out, cfg))
                        {
                            Ok(written_ops) => {
                                last_exp.store(cur, Ordering::Release);
                                let cnt = exp_ctr.fetch_add(1, Ordering::Release) + 1;
                                info!(
                                    total_ops = written_ops,
                                    exports_completed = cnt,
                                    path = %exp_out.display(),
                                    "verified background rolling CSV export committed"
                                );
                            }
                            Err(err) => {
                                warn!("background rolling export skipped/failed: {err}");
                            }
                        }
                        stopped = match lock.lock() {
                            Ok(g) => g,
                            Err(e) => e.into_inner(),
                        };
                    }
                }
            });
        }

        for _ in 0..fast_n {
            let rx = fast_rx.clone();
            let tx = res_tx.clone();
            let sc = Arc::clone(&scanner);
            let cancel_flag = Arc::clone(&cancel);
            scope.spawn(move || {
                let mut c_ws = ConstructWorkspace::default();
                let mut l_ws = LnsWorkspace::default();
                while let Ok(job) = rx.recv() {
                    let res = execute_fast_job(
                        &job,
                        sc.as_ref(),
                        &mut c_ws,
                        &mut l_ws,
                        cancel_flag.as_ref(),
                    );
                    if tx.send(res).is_err() {
                        break;
                    }
                }
            });
        }

        for _ in 0..heavy_n {
            let rx = heavy_rx.clone();
            let tx = res_tx.clone();
            let sc = Arc::clone(&scanner);
            let backend = cfg.backend.clone();
            let sw = cfg.solver_workers;
            let me = cfg.max_elites;
            let cancel_flag = Arc::clone(&cancel);
            scope.spawn(move || {
                let mut l_ws = LnsWorkspace::default();
                while let Ok(job) = rx.recv() {
                    let res = execute_heavy_job(
                        &job,
                        &backend,
                        sw,
                        me,
                        sc.as_ref(),
                        &mut l_ws,
                        &cancel_flag,
                    );
                    if tx.send(res).is_err() {
                        break;
                    }
                }
            });
        }

        for _ in 0..gpu_n {
            let rx = gpu_rx.clone();
            let tx = res_tx.clone();
            let sc = Arc::clone(&scanner);
            let cancel_flag = Arc::clone(&cancel);
            scope.spawn(move || {
                let mut scratch = FrontierScratch::default();
                let mut l_ws = LnsWorkspace::default();
                while let Ok(job) = rx.recv() {
                    let res = execute_gpu_job(
                        &job,
                        sc.as_ref(),
                        &mut scratch,
                        &mut l_ws,
                        cancel_flag.as_ref(),
                    );
                    if tx.send(res).is_err() {
                        break;
                    }
                }
            });
        }

        drop(fast_rx);
        drop(heavy_rx);
        drop(gpu_rx);
        drop(res_tx);

        let mut fast_tx_opt = Some(fast_tx);
        let mut heavy_tx_opt = Some(heavy_tx);
        let mut gpu_tx_opt = Some(gpu_tx);

        let mut in_flight_q = [0usize; 3];
        let queue_cap = [
            fast_n + 2,
            heavy_n.saturating_add(1).min(heavy_n * 2),
            gpu_n.saturating_add(1).min(gpu_n * 2),
        ];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.seed ^ 0xA55A_C0DE);
        let mut job_seq = 0u64;
        let mut dirty_bandit: HashMap<(usize, usize), BanditArmRow> = HashMap::new();
        let mut last_flush = Instant::now();
        let mut last_tel = Instant::now();
        let n_puz = runtimes.len();
        let stride = coprime_stride(n_puz);

        loop {
            let now = Instant::now();
            let stop_requested =
                now >= deadline || cfg.stop_file.as_ref().is_some_and(|p| p.exists());

            if stop_requested {
                cancel.store(true, Ordering::Release);
                fast_tx_opt = None;
                heavy_tx_opt = None;
                gpu_tx_opt = None;
                if in_flight_q.iter().sum::<usize>() == 0 {
                    break;
                }
            } else {
                let mut dispatched_any_q = false;
                for (q, cap) in [
                    (QueueKind::FastCpu, queue_cap[0]),
                    (QueueKind::HeavyCpu, queue_cap[1]),
                    (QueueKind::Gpu, queue_cap[2]),
                ] {
                    let qi = queue_idx(q);
                    while in_flight_q[qi] < cap {
                        let mut best_pick: Option<(f64, usize, ArmKind)> = None;
                        let scan_count = n_puz.min(96);
                        let offset = rng.random_range(0..n_puz);

                        for step in 0..scan_count {
                            let idx = (offset + step * stride) % n_puz;
                            let rt = &runtimes[idx];
                            if rt.in_flight {
                                continue;
                            }
                            let precond = PuzzlePrecond {
                                bkp_ops: rt.bkp_ops,
                                hard_lb: rt.hard_lb,
                                elite_count: rt.elite_count,
                                bridge_count: rt.bridge_count,
                                is_tiny: rt.is_tiny,
                                has_novel_since_recombine: rt.has_novel_since_recombine,
                            };
                            let headroom_gap = if rt.bkp_ops == usize::MAX {
                                10.0
                            } else {
                                ((rt.bkp_ops as f64) - rt.ach_floor).max(0.5)
                            };
                            for arm in ArmKind::ALL {
                                if arm.queue() != q || !check_precondition(arm, &precond) {
                                    continue;
                                }
                                let s = rt.arms[arm.index()].sample_score(
                                    &mut rng,
                                    rt.puzzle_clock,
                                    headroom_gap,
                                    cfg.theta_fresh,
                                    cfg.tau_fresh,
                                );
                                if best_pick.is_none_or(|(bs, _, _)| s > bs) {
                                    best_pick = Some((s, idx, arm));
                                }
                            }
                        }

                        if best_pick.is_none() && n_puz > scan_count {
                            for (idx, rt) in runtimes.iter().enumerate() {
                                if rt.in_flight {
                                    continue;
                                }
                                let precond = PuzzlePrecond {
                                    bkp_ops: rt.bkp_ops,
                                    hard_lb: rt.hard_lb,
                                    elite_count: rt.elite_count,
                                    bridge_count: rt.bridge_count,
                                    is_tiny: rt.is_tiny,
                                    has_novel_since_recombine: rt.has_novel_since_recombine,
                                };
                                let headroom_gap = if rt.bkp_ops == usize::MAX {
                                    10.0
                                } else {
                                    ((rt.bkp_ops as f64) - rt.ach_floor).max(0.5)
                                };
                                for arm in ArmKind::ALL {
                                    if arm.queue() != q || !check_precondition(arm, &precond) {
                                        continue;
                                    }
                                    let s = rt.arms[arm.index()].sample_score(
                                        &mut rng,
                                        rt.puzzle_clock,
                                        headroom_gap,
                                        cfg.theta_fresh,
                                        cfg.tau_fresh,
                                    );
                                    if best_pick.is_none_or(|(bs, _, _)| s > bs) {
                                        best_pick = Some((s, idx, arm));
                                    }
                                }
                            }
                        }

                        let Some((_, idx, arm)) = best_pick else {
                            break;
                        };
                        let max_elites_load = if q == QueueKind::HeavyCpu {
                            cfg.max_elites.max(2)
                        } else {
                            2
                        };
                        let (candidates, deferred_elites, bridges, _, _) =
                            load_candidates_with_deferred(
                                &store,
                                &runtimes[idx].puzzle,
                                max_elites_load,
                            )?;

                        job_seq = job_seq.wrapping_add(1);
                        let job_budget_secs = match q {
                            QueueKind::FastCpu | QueueKind::Gpu => 1.5,
                            QueueKind::HeavyCpu => 2.5,
                        };
                        let job_deadline = (Instant::now()
                            + Duration::from_secs_f64(job_budget_secs))
                        .min(deadline);
                        let job = WorkerJob {
                            puzzle_idx: idx,
                            arm,
                            seed: cfg.seed ^ job_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                            deadline: job_deadline,
                            puzzle: runtimes[idx].puzzle.clone(),
                            candidates,
                            deferred_elites,
                            bridges,
                        };
                        let sent = match q {
                            QueueKind::FastCpu => fast_tx_opt
                                .as_ref()
                                .is_some_and(|tx| tx.try_send(job).is_ok()),
                            QueueKind::HeavyCpu => heavy_tx_opt
                                .as_ref()
                                .is_some_and(|tx| tx.try_send(job).is_ok()),
                            QueueKind::Gpu => gpu_tx_opt
                                .as_ref()
                                .is_some_and(|tx| tx.try_send(job).is_ok()),
                        };
                        if !sent {
                            break;
                        }
                        runtimes[idx].in_flight = true;
                        in_flight_q[qi] += 1;
                        dispatched_any_q = true;
                    }
                }
                if !dispatched_any_q
                    && in_flight_q.iter().sum::<usize>() == 0
                    && runtimes.iter().all(|rt| {
                        let pre = PuzzlePrecond {
                            bkp_ops: rt.bkp_ops,
                            hard_lb: rt.hard_lb,
                            elite_count: rt.elite_count,
                            bridge_count: rt.bridge_count,
                            is_tiny: rt.is_tiny,
                            has_novel_since_recombine: rt.has_novel_since_recombine,
                        };
                        rt.bkp_ops <= rt.hard_lb
                            || !ArmKind::ALL.iter().any(|&a| check_precondition(a, &pre))
                    })
                {
                    info!("all puzzles saturated or no eligible arms remaining; exiting early");
                    break;
                }
            }

            let first_msg = if stop_requested {
                res_rx.recv()
            } else {
                match res_rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(m) => Ok(m),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            };
            let Ok(first) = first_msg else {
                break;
            };

            let mut batch = vec![first];
            while let Ok(more) = res_rx.try_recv() {
                batch.push(more);
            }

            let mut any_saved_now = false;
            for res in batch {
                let qi = queue_idx(res.arm.queue());
                in_flight_q[qi] = in_flight_q[qi].saturating_sub(1);

                let rt = &mut runtimes[res.puzzle_idx];
                rt.in_flight = false;
                if res.cancelled {
                    continue;
                }

                jobs_completed += 1;
                queue_jobs_arr[qi] += 1;
                arm_jobs_arr[res.arm.index()] += 1;
                rt.puzzle_clock += res.cost_quanta;

                let mut novelty_discovered = false;
                let mut delta_l = 0usize;

                if let Some(ref best) = res.best_cand {
                    let prev_ops = rt.bkp_ops;
                    if store.promote_bkp(&rt.puzzle, best)? {
                        let new_ops = best.program.len();
                        let new_peak = best.peak_regs;
                        rt.bkp_ops = new_ops;
                        rt.peak_regs = new_peak;
                        if prev_ops == usize::MAX {
                            current_total_ops = current_total_ops.saturating_add(new_ops);
                            saved_since_export += 1;
                            saved_ops_atomic.fetch_add(1, Ordering::Release);
                            jobs_improved += 1;
                            arm_wins_arr[res.arm.index()] += 1;
                            any_saved_now = true;
                        } else if new_ops < prev_ops {
                            delta_l = prev_ops - new_ops;
                            current_total_ops = current_total_ops.saturating_sub(delta_l);
                            saved_since_export += delta_l;
                            saved_ops_atomic.fetch_add(delta_l, Ordering::Release);
                            jobs_improved += 1;
                            arm_wins_arr[res.arm.index()] += 1;
                            any_saved_now = true;
                        }
                        novelty_discovered = true;
                    }
                }

                if !res.extra_elites.is_empty() {
                    let req_targets = rt.puzzle.required_targets();
                    for e in &res.extra_elites {
                        let cone_costs = compute_cone_costs(&req_targets, &e.dag);
                        let cone_json = serde_json::to_string(&cone_costs).ok();
                        if store.insert_elite(&rt.puzzle.id, e, cone_json.as_deref())? {
                            rt.elite_count += 1;
                            elites_added += 1;
                            novelty_discovered = true;
                            record_dag_edge_origins(
                                &e.dag,
                                res.arm,
                                &mut rt.edge_origins,
                                MAX_EDGE_ORIGINS_PER_PUZZLE,
                            );
                        }
                    }
                }

                if !res.bridges.is_empty() {
                    let inserted = store.insert_bridges(&rt.puzzle.id, &res.bridges)?;
                    if inserted > 0 {
                        rt.bridge_count += inserted;
                        bridges_added += inserted;
                        novelty_discovered = true;
                        for b in &res.bridges {
                            if rt.edge_origins.len() < MAX_EDGE_ORIGINS_PER_PUZZLE {
                                let key =
                                    canonical_edge_key(b.op, b.left_val, b.right_val, b.result_val);
                                rt.edge_origins.entry(key).or_insert(res.arm);
                            }
                        }
                    }
                }

                if res.arm == ArmKind::Recombine {
                    rt.has_novel_since_recombine = false;
                }
                if novelty_discovered {
                    rt.has_novel_since_recombine = true;
                    rt.arms[ArmKind::Recombine.index()].reheat(0.75, rt.puzzle_clock);
                    rt.arms[ArmKind::MemeticBurst.index()].reheat(0.50, rt.puzzle_clock);
                    dirty_bandit.insert(
                        (res.puzzle_idx, ArmKind::Recombine.index()),
                        rt.arms[ArmKind::Recombine.index()]
                            .to_row(&rt.puzzle.id, ArmKind::Recombine),
                    );
                    dirty_bandit.insert(
                        (res.puzzle_idx, ArmKind::MemeticBurst.index()),
                        rt.arms[ArmKind::MemeticBurst.index()]
                            .to_row(&rt.puzzle.id, ArmKind::MemeticBurst),
                    );
                }

                if delta_l > 0
                    && let Some(ref best) = res.best_cand
                {
                    let credits = if res.arm == ArmKind::Recombine {
                        split_delayed_credit(delta_l, res.arm, &best.dag, &rt.edge_origins)
                    } else {
                        vec![(res.arm, delta_l as f64)]
                    };
                    for (c_arm, share) in credits {
                        let cost = if c_arm == res.arm {
                            res.cost_quanta
                        } else {
                            0.1
                        };
                        let ai = c_arm.index();
                        rt.arms[ai].update(share, cost, c_arm.discount(), rt.puzzle_clock);
                        arm_credit_arr[ai] += share;
                        dirty_bandit.insert(
                            (res.puzzle_idx, ai),
                            rt.arms[ai].to_row(&rt.puzzle.id, c_arm),
                        );
                    }
                } else {
                    let ai = res.arm.index();
                    rt.arms[ai].update(0.0, res.cost_quanta, res.arm.discount(), rt.puzzle_clock);
                    dirty_bandit.insert(
                        (res.puzzle_idx, ai),
                        rt.arms[ai].to_row(&rt.puzzle.id, res.arm),
                    );
                }
            }

            if any_saved_now
                || dirty_bandit.len() >= 20
                || last_flush.elapsed() >= Duration::from_secs(2)
            {
                let rows: Vec<BanditArmRow> = dirty_bandit.drain().map(|(_, r)| r).collect();
                store.upsert_bandit_stats(&rows)?;
                last_flush = Instant::now();
            }

            if !use_bg_export
                && let Some(ref exp_path) = cfg.export_path
                && saved_since_export >= cfg.export_every_saved.max(1)
            {
                let written_ops = verified_atomic_export(&store, exp_path, cfg)?;
                exports_completed += 1;
                exports_done_atomic.fetch_add(1, Ordering::Release);
                last_exported_ops
                    .store(saved_ops_atomic.load(Ordering::Acquire), Ordering::Release);
                saved_since_export = 0;
                info!(
                    total_ops = written_ops,
                    exports_completed,
                    path = %exp_path.display(),
                    "verified rolling CSV export committed"
                );
            }

            if last_tel.elapsed() >= Duration::from_secs(15) {
                let exp_cnt = if use_bg_export {
                    exports_done_atomic.load(Ordering::Acquire)
                } else {
                    exports_completed
                };
                let tel = build_telemetry(
                    start.elapsed().as_secs_f64(),
                    current_total_ops,
                    initial_total_ops,
                    total_hard_lb,
                    total_ach_floor,
                    jobs_completed,
                    jobs_improved,
                    elites_added,
                    bridges_added,
                    exp_cnt,
                    cuda_active,
                    &queue_jobs_arr,
                    &arm_jobs_arr,
                    &arm_wins_arr,
                    &arm_credit_arr,
                );
                info!(
                    elapsed_sec = format!("{:.1}", tel.elapsed_sec),
                    total_ops = tel.total_ops,
                    ops_saved = tel.ops_saved,
                    jobs_completed = tel.jobs_completed,
                    jobs_improved = tel.jobs_improved,
                    elites_added = tel.elites_added,
                    bridges_added = tel.bridges_added,
                    "campaign heartbeat"
                );
                if let Some(ref tp) = cfg.telemetry_path {
                    write_telemetry_json(tp, &tel);
                }
                last_tel = Instant::now();
            }
        }

        if !dirty_bandit.is_empty() {
            let rows: Vec<BanditArmRow> = dirty_bandit.drain().map(|(_, r)| r).collect();
            store.upsert_bandit_stats(&rows)?;
        }
        Ok(())
    })?;

    if use_bg_export {
        exports_completed = exports_done_atomic.load(Ordering::Acquire);
    }
    let has_unexported_saves =
        saved_ops_atomic.load(Ordering::Acquire) > last_exported_ops.load(Ordering::Acquire);
    if let Some(ref exp_path) = cfg.export_path
        && (has_unexported_saves || !exp_path.exists())
    {
        let _ = verified_atomic_export(&store, exp_path, cfg)?;
        exports_completed += 1;
    }

    store.checkpoint_wal()?;

    let final_stats = store.stats(Some(cfg.practice))?;
    let final_total_ops = final_stats.total_ops;
    let ops_saved = initial_total_ops.saturating_sub(final_total_ops);
    let final_tel = build_telemetry(
        start.elapsed().as_secs_f64(),
        final_total_ops,
        initial_total_ops,
        total_hard_lb,
        total_ach_floor,
        jobs_completed,
        jobs_improved,
        elites_added,
        bridges_added,
        exports_completed,
        cuda_active,
        &queue_jobs_arr,
        &arm_jobs_arr,
        &arm_wins_arr,
        &arm_credit_arr,
    );
    if let Some(ref tp) = cfg.telemetry_path {
        write_telemetry_json(tp, &final_tel);
    }

    Ok(CampaignSummary {
        puzzles: runtimes.len(),
        initial_total_ops,
        final_total_ops,
        ops_saved,
        total_hard_lb,
        total_ach_floor,
        jobs_completed,
        jobs_improved,
        elites_added,
        bridges_added,
        exports_completed,
        cuda_active,
        elapsed_sec: start.elapsed().as_secs_f64(),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_telemetry(
    elapsed_sec: f64,
    total_ops: usize,
    initial_total_ops: usize,
    total_hard_lb: usize,
    total_ach_floor: f64,
    jobs_completed: usize,
    jobs_improved: usize,
    elites_added: usize,
    bridges_added: usize,
    exports_completed: usize,
    cuda_active: bool,
    queue_jobs_arr: &[usize; 3],
    arm_jobs_arr: &[usize; ArmKind::COUNT],
    arm_wins_arr: &[usize; ArmKind::COUNT],
    arm_credit_arr: &[f64; ArmKind::COUNT],
) -> CampaignTelemetry {
    let mut queue_jobs = BTreeMap::new();
    for q in [QueueKind::FastCpu, QueueKind::HeavyCpu, QueueKind::Gpu] {
        queue_jobs.insert(queue_name(q).to_owned(), queue_jobs_arr[queue_idx(q)]);
    }
    let mut arm_jobs = BTreeMap::new();
    let mut arm_wins = BTreeMap::new();
    let mut arm_credit_sum = BTreeMap::new();
    for arm in ArmKind::ALL {
        let idx = arm.index();
        arm_jobs.insert(arm.as_str().to_owned(), arm_jobs_arr[idx]);
        arm_wins.insert(arm.as_str().to_owned(), arm_wins_arr[idx]);
        arm_credit_sum.insert(arm.as_str().to_owned(), arm_credit_arr[idx]);
    }
    CampaignTelemetry {
        elapsed_sec,
        total_ops,
        initial_total_ops,
        ops_saved: initial_total_ops.saturating_sub(total_ops),
        total_hard_lb,
        total_ach_floor,
        jobs_completed,
        jobs_improved,
        elites_added,
        bridges_added,
        exports_completed,
        cuda_active,
        queue_jobs,
        arm_jobs,
        arm_wins,
        arm_credit_sum,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coprime_stride_avoids_aliasing_for_all_partition_sizes() {
        assert_eq!(coprime_stride(1), 1);
        assert_eq!(coprime_stride(7), 11);
        assert_eq!(coprime_stride(14), 11);
        assert_eq!(coprime_stride(105), 11);
        assert_eq!(coprime_stride(7 * 11 * 13), 17);
        for n in 1..=2_000 {
            let s = coprime_stride(n);
            assert_eq!(gcd_usize(s, n), 1, "stride {s} not coprime to {n}");
        }
    }
}
