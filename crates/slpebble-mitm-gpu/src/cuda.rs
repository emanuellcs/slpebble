//! Feature-gated NVIDIA CUDA affine cofactor scanner and deep-rebuild kernels using `cudarc`.

use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use hashbrown::HashSet;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{
    AffineFilter, AffineHit, AffineScanner, FrontierScratch, PathStep, U64BuildHasher,
    build_frontiers,
};
use thiserror::Error;
use tracing::warn;

use crate::bloom::{BlockedBloomFilter, DEFAULT_BITS_PER_KEY};
use crate::deep_rebuild::{
    DeepRebuildConfig, DeepRebuildHit, DeepRebuildKind, HORNER_NO_C_SENTINEL,
    HORNER_NO_INV3_SENTINEL, build_e1_map, build_open_hash_table, collect_stratified_frontier,
    forward_step_from_inv, inverse_predecessors, materialize_from_frontier, select_rebuild_subpool,
    verify_steps_from_vkeep,
};
use crate::reciprocal::{MAX_DIVISOR_60, Reciprocal60};

const AFFINE_PTX_SOURCE: &str = include_str!(env!("SLPEBBLE_AFFINE_PTX"));
const DEEP_REBUILD_PTX_SOURCE: &str = include_str!(env!("SLPEBBLE_DEEP_REBUILD_PTX"));
const KERNEL_THREADS: u32 = 128;
const HORNER_MAX_SHARED_V: usize = 256;
const MAX_GPU_HITS: usize = 65_536;
const MAX_GRID_Y: usize = 65_535;

/// Errors returned by fallible CUDA scanner and deep-rebuild operations.
#[derive(Debug, Error)]
pub enum GpuError {
    /// Underlying CUDA driver or NVRTC error reported by `cudarc`.
    #[error("CUDA driver error: {0}")]
    Driver(#[from] DriverError),
    /// Internal device state mutex was poisoned by a panic on another thread.
    #[error("CUDA device state mutex poisoned")]
    MutexPoisoned,
    /// Input dimensions exceeded kernel scalar or grid limits.
    #[error("CUDA dimension overflow for {0}")]
    DimensionOverflow(&'static str),
}

struct AffineDeviceBuffers {
    u_vals: CudaSlice<u64>,
    u_magics: CudaSlice<u64>,
    u_shifts: CudaSlice<u8>,
    targets: CudaSlice<u64>,
    bloom_words: CudaSlice<u32>,
    w_bloom_words: CudaSlice<u32>,
    f2_table_keys: CudaSlice<u64>,
    stage1_packed: CudaSlice<u32>,
    stage1_u: CudaSlice<u32>,
    stage1_count: CudaSlice<u32>,
    hit_target_u_flags: CudaSlice<u32>,
    hit_v: CudaSlice<u64>,
    hit_w: CudaSlice<u64>,
    hit_count: CudaSlice<u32>,
}

struct AffineHostScratch {
    count_u32: [u32; 1],
    hit_target_u_flags: Vec<u32>,
    hit_v: Vec<u64>,
    hit_w: Vec<u64>,
}

impl AffineHostScratch {
    fn new(cap: usize) -> Self {
        Self {
            count_u32: [0u32; 1],
            hit_target_u_flags: vec![0u32; cap * 2],
            hit_v: vec![0u64; cap],
            hit_w: vec![0u64; cap],
        }
    }

    fn ensure_cap(&mut self, cap: usize) {
        if self.hit_v.len() < cap {
            self.hit_target_u_flags.resize(cap * 2, 0);
            self.hit_v.resize(cap, 0);
            self.hit_w.resize(cap, 0);
        }
    }
}

struct F2EpochCache {
    raw_input: Vec<u64>,
    value_limit: u64,
    bits_per_key: usize,
    exact_f2: HashSet<u64, U64BuildHasher>,
    num_blocks: u32,
    table_mask: u32,
    valid: bool,
}

impl F2EpochCache {
    fn empty() -> Self {
        Self {
            raw_input: Vec::new(),
            value_limit: 0,
            bits_per_key: 0,
            exact_f2: HashSet::default(),
            num_blocks: 0,
            table_mask: 0,
            valid: false,
        }
    }

    fn matches(&self, f2_values: &[u64], value_limit: u64, bits_per_key: usize) -> bool {
        self.valid
            && self.value_limit == value_limit
            && self.bits_per_key == bits_per_key
            && self.raw_input.as_slice() == f2_values
    }
}

struct WBloomCache {
    raw_input: Vec<u64>,
    value_limit: u64,
    bits_per_key: usize,
    exact_w: HashSet<u64, U64BuildHasher>,
    num_blocks: u32,
    valid: bool,
}

impl WBloomCache {
    fn empty() -> Self {
        Self {
            raw_input: Vec::new(),
            value_limit: 0,
            bits_per_key: 0,
            exact_w: HashSet::default(),
            num_blocks: 0,
            valid: false,
        }
    }

    fn matches(&self, w_values: &[u64], value_limit: u64, bits_per_key: usize) -> bool {
        self.valid
            && self.value_limit == value_limit
            && self.bits_per_key == bits_per_key
            && self.raw_input.as_slice() == w_values
    }
}

struct AffineGpuState {
    stream: Arc<CudaStream>,
    stage1_fn: CudaFunction,
    stage2_fn: CudaFunction,
    bufs: AffineDeviceBuffers,
    host: AffineHostScratch,
    f2_cache: F2EpochCache,
    w_cache: WBloomCache,
}

struct Stage1Launch {
    num_u: u32,
    num_targets: u32,
    num_blocks: u32,
    max_w_bits: u32,
    w_num_blocks: u32,
    value_limit: u64,
    max_stage1: u32,
}

struct Stage2Launch {
    num_stage1: u32,
    table_mask: u32,
    value_limit: u64,
    max_hits: u32,
}

/// Persistent GPU-accelerated 60-bit reciprocal affine scanner (`--features cuda`).
pub struct CudaAffineScanner {
    /// Bloom bits allocated per `F2(P)` and residual filter key (`DEFAULT_BITS_PER_KEY = 28`).
    pub bits_per_key: usize,
    state: Mutex<AffineGpuState>,
}

impl CudaAffineScanner {
    /// Initializes persistent CUDA context, module, and scratch device pools on `ordinal`.
    pub fn try_new(ordinal: usize) -> Result<Self, GpuError> {
        let ctx = CudaContext::new(ordinal)?;
        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(AFFINE_PTX_SOURCE))?;
        let stage1_fn = module.load_function("affine_scan_stage1")?;
        let stage2_fn = module.load_function("affine_scan_stage2")?;
        let bufs = AffineDeviceBuffers {
            u_vals: stream.alloc_zeros::<u64>(4_096)?,
            u_magics: stream.alloc_zeros::<u64>(4_096)?,
            u_shifts: stream.alloc_zeros::<u8>(4_096)?,
            targets: stream.alloc_zeros::<u64>(256)?,
            bloom_words: stream.alloc_zeros::<u32>(65_536)?,
            w_bloom_words: stream.alloc_zeros::<u32>(16)?,
            f2_table_keys: stream.alloc_zeros::<u64>(1_048_576)?,
            stage1_packed: stream.alloc_zeros::<u32>(65_536)?,
            stage1_u: stream.alloc_zeros::<u32>(65_536)?,
            stage1_count: stream.alloc_zeros::<u32>(1)?,
            hit_target_u_flags: stream.alloc_zeros::<u32>(4_096)?,
            hit_v: stream.alloc_zeros::<u64>(2_048)?,
            hit_w: stream.alloc_zeros::<u64>(2_048)?,
            hit_count: stream.alloc_zeros::<u32>(1)?,
        };
        Ok(Self {
            bits_per_key: DEFAULT_BITS_PER_KEY,
            state: Mutex::new(AffineGpuState {
                stream,
                stage1_fn,
                stage2_fn,
                bufs,
                host: AffineHostScratch::new(2_048),
                f2_cache: F2EpochCache::empty(),
                w_cache: WBloomCache::empty(),
            }),
        })
    }

    /// Explicitly uploads and caches `f2_values` into resident device Bloom and hash tables.
    pub fn upload_f2_table(&self, f2_values: &[u64], value_limit: u64) -> Result<(), GpuError> {
        let mut state = self.state.lock().map_err(|_| GpuError::MutexPoisoned)?;
        ensure_f2_uploaded(&mut state, f2_values, value_limit, self.bits_per_key)?;
        Ok(())
    }

    /// Fallible unfiltered affine cofactor scan returning typed [`GpuError`] on failure.
    pub fn try_scan_affine(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
    ) -> Result<Vec<AffineHit>, GpuError> {
        self.try_scan_affine_impl(
            u_candidates,
            f2_values,
            targets,
            value_limit,
            max_hits,
            None,
        )
    }

    /// Fallible Dual-Bloom filtered affine cofactor scan returning typed [`GpuError`] on failure.
    pub fn try_scan_affine_filtered(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
        filter: &AffineFilter<'_>,
    ) -> Result<Vec<AffineHit>, GpuError> {
        self.try_scan_affine_impl(
            u_candidates,
            f2_values,
            targets,
            value_limit,
            max_hits,
            Some(filter),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_scan_affine_impl(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
        filter: Option<&AffineFilter<'_>>,
    ) -> Result<Vec<AffineHit>, GpuError> {
        if max_hits == 0
            || value_limit == 0
            || u_candidates.is_empty()
            || f2_values.is_empty()
            || targets.is_empty()
        {
            return Ok(Vec::new());
        }

        let max_legal = value_limit.min(MAX_DIVISOR_60);
        let mut u_vals = Vec::with_capacity(u_candidates.len());
        let mut u_magics = Vec::with_capacity(u_candidates.len());
        let mut u_shifts = Vec::with_capacity(u_candidates.len());
        let mut seen_u: HashSet<u64, U64BuildHasher> =
            HashSet::with_capacity_and_hasher(u_candidates.len(), U64BuildHasher::default());
        for &u in u_candidates {
            if u >= 1
                && u <= max_legal
                && seen_u.insert(u)
                && let Some(rec) = Reciprocal60::new(u)
            {
                u_vals.push(rec.divisor);
                u_magics.push(rec.magic);
                u_shifts.push(rec.shift);
            }
        }

        let mut clean_targets = Vec::with_capacity(targets.len());
        let mut clean_target_indices = Vec::with_capacity(targets.len());
        for (orig_idx, &t) in targets.iter().enumerate() {
            let Ok(target_u16) = u16::try_from(orig_idx) else {
                break;
            };
            if (1..=max_legal).contains(&t) {
                clean_targets.push(t);
                clean_target_indices.push(target_u16);
            }
        }
        if u_vals.is_empty() || clean_targets.is_empty() {
            return Ok(Vec::new());
        }

        let max_stage1 = u_vals
            .len()
            .saturating_mul(clean_targets.len())
            .saturating_mul(2)
            .clamp(1_024, 2_000_000);
        let capped_hits = max_hits.min(MAX_GPU_HITS);
        let max_w_bits = filter.and_then(|f| f.max_w_bits).map_or(0u32, u32::from);

        let num_u_u32 =
            u32::try_from(u_vals.len()).map_err(|_| GpuError::DimensionOverflow("u"))?;
        let num_targets_u32 = u32::try_from(clean_targets.len())
            .map_err(|_| GpuError::DimensionOverflow("targets"))?;
        let max_stage1_u32 =
            u32::try_from(max_stage1).map_err(|_| GpuError::DimensionOverflow("stage1"))?;
        let max_hits_u32 =
            u32::try_from(capped_hits).map_err(|_| GpuError::DimensionOverflow("hits"))?;

        let mut state = self.state.lock().map_err(|_| GpuError::MutexPoisoned)?;
        if !ensure_f2_uploaded(&mut state, f2_values, value_limit, self.bits_per_key)? {
            return Ok(Vec::new());
        }
        let w_num_blocks = if let Some(w_slice) = filter.and_then(|f| f.w_allowed) {
            ensure_w_uploaded(&mut state, w_slice, value_limit, self.bits_per_key)?
        } else {
            0u32
        };

        let stream = Arc::clone(&state.stream);
        ensure_slice_len(&stream, &mut state.bufs.u_vals, u_vals.len())?;
        ensure_slice_len(&stream, &mut state.bufs.u_magics, u_magics.len())?;
        ensure_slice_len(&stream, &mut state.bufs.u_shifts, u_shifts.len())?;
        ensure_slice_len(&stream, &mut state.bufs.targets, clean_targets.len())?;
        ensure_slice_len(&stream, &mut state.bufs.stage1_packed, max_stage1)?;
        ensure_slice_len(&stream, &mut state.bufs.stage1_u, max_stage1)?;
        ensure_slice_len(&stream, &mut state.bufs.hit_target_u_flags, capped_hits * 2)?;
        ensure_slice_len(&stream, &mut state.bufs.hit_v, capped_hits)?;
        ensure_slice_len(&stream, &mut state.bufs.hit_w, capped_hits)?;
        state.host.ensure_cap(capped_hits);

        stream.memcpy_htod(&u_vals, &mut state.bufs.u_vals)?;
        stream.memcpy_htod(&u_magics, &mut state.bufs.u_magics)?;
        stream.memcpy_htod(&u_shifts, &mut state.bufs.u_shifts)?;
        stream.memcpy_htod(&clean_targets, &mut state.bufs.targets)?;
        stream.memset_zeros(&mut state.bufs.stage1_count)?;
        stream.memset_zeros(&mut state.bufs.hit_count)?;

        let s1_params = Stage1Launch {
            num_u: num_u_u32,
            num_targets: num_targets_u32,
            num_blocks: state.f2_cache.num_blocks,
            max_w_bits,
            w_num_blocks,
            value_limit,
            max_stage1: max_stage1_u32,
        };
        launch_stage1_kernel(&state, &s1_params)?;

        {
            let g = &mut *state;
            stream.memcpy_dtoh(&g.bufs.stage1_count, &mut g.host.count_u32)?;
        }
        let num_stage1 = (state.host.count_u32[0] as usize).min(max_stage1);
        if num_stage1 == 0 {
            return Ok(Vec::new());
        }

        let num_stage1_u32 =
            u32::try_from(num_stage1).map_err(|_| GpuError::DimensionOverflow("stage1_count"))?;
        let s2_params = Stage2Launch {
            num_stage1: num_stage1_u32,
            table_mask: state.f2_cache.table_mask,
            value_limit,
            max_hits: max_hits_u32,
        };
        launch_stage2_kernel(&state, &s2_params)?;

        {
            let g = &mut *state;
            stream.memcpy_dtoh(&g.bufs.hit_count, &mut g.host.count_u32)?;
        }
        let num_hits = (state.host.count_u32[0] as usize).min(capped_hits);
        if num_hits == 0 {
            return Ok(Vec::new());
        }

        // Transfer only active compacted hit slices into reusable host buffers.
        {
            let g = &mut *state;
            let flags_view = g.bufs.hit_target_u_flags.slice(0..(num_hits * 2));
            let v_view = g.bufs.hit_v.slice(0..num_hits);
            let w_view = g.bufs.hit_w.slice(0..num_hits);
            stream.memcpy_dtoh(
                &flags_view,
                &mut g.host.hit_target_u_flags[..(num_hits * 2)],
            )?;
            stream.memcpy_dtoh(&v_view, &mut g.host.hit_v[..num_hits])?;
            stream.memcpy_dtoh(&w_view, &mut g.host.hit_w[..num_hits])?;
        }

        // Re-verify every GPU hit on CPU using checked_apply and exact sets before admission.
        let mut verified = Vec::with_capacity(num_hits);
        let check_w_set = w_num_blocks > 0;
        for slot in 0..num_hits {
            let packed0 = state.host.hit_target_u_flags[slot * 2];
            let u_idx = state.host.hit_target_u_flags[slot * 2 + 1] as usize;
            let ti = (packed0 >> 2) as usize;
            let flags = packed0 & 3;
            let v = state.host.hit_v[slot];
            let w = state.host.hit_w[slot];
            let Some(&t) = clean_targets.get(ti) else {
                continue;
            };
            let Some(&target_idx) = clean_target_indices.get(ti) else {
                continue;
            };
            let Some(&u) = u_vals.get(u_idx) else {
                continue;
            };
            let exact_div = flags == 2;
            let add_w = flags == 1;
            if !exact_div && w > 0 {
                if max_w_bits > 0 && max_w_bits < 64 && 64 - w.leading_zeros() > max_w_bits {
                    continue;
                }
                if check_w_set && !state.w_cache.exact_w.contains(&w) {
                    continue;
                }
            }
            let legal = if exact_div {
                w == 0 && checked_apply(Op::Mul, u, v, value_limit) == Some(t)
            } else if add_w {
                checked_apply(Op::Mul, u, v, value_limit)
                    .and_then(|p| checked_apply(Op::Add, p, w, value_limit))
                    == Some(t)
            } else {
                checked_apply(Op::Mul, u, v, value_limit)
                    .and_then(|p| checked_apply(Op::Sub, p, w, value_limit))
                    == Some(t)
            };
            if legal && state.f2_cache.exact_f2.contains(&v) {
                verified.push(AffineHit {
                    target_idx,
                    u_val: u,
                    v_val: v,
                    w_val: w,
                    add_w,
                    exact_div,
                });
            }
        }
        Ok(verified)
    }
}

impl AffineScanner for CudaAffineScanner {
    fn scan_affine(
        &self,
        u_candidates: &[u64],
        f2_values: &[u64],
        targets: &[u64],
        value_limit: u64,
        max_hits: usize,
    ) -> Vec<AffineHit> {
        match self.try_scan_affine(u_candidates, f2_values, targets, value_limit, max_hits) {
            Ok(hits) => hits,
            Err(err) => {
                warn!("CudaAffineScanner failed: {err}");
                Vec::new()
            }
        }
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
        match self.try_scan_affine_filtered(
            u_candidates,
            f2_values,
            targets,
            value_limit,
            max_hits,
            filter,
        ) {
            Ok(hits) => hits,
            Err(err) => {
                warn!("CudaAffineScanner filtered scan failed: {err}");
                Vec::new()
            }
        }
    }
}

fn ensure_f2_uploaded(
    state: &mut AffineGpuState,
    f2_values: &[u64],
    value_limit: u64,
    bits_per_key: usize,
) -> Result<bool, GpuError> {
    if state.f2_cache.matches(f2_values, value_limit, bits_per_key) {
        return Ok(!state.f2_cache.exact_f2.is_empty());
    }
    let mut exact_f2: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(f2_values.len(), U64BuildHasher::default());
    let mut clean_f2 = Vec::with_capacity(f2_values.len());
    for &v in f2_values {
        if v >= 1 && v <= value_limit && exact_f2.insert(v) {
            clean_f2.push(v);
        }
    }
    if clean_f2.is_empty() {
        state.f2_cache = F2EpochCache {
            raw_input: f2_values.to_vec(),
            value_limit,
            bits_per_key,
            exact_f2,
            num_blocks: 0,
            table_mask: 0,
            valid: true,
        };
        return Ok(false);
    }

    let bloom = BlockedBloomFilter::build(&clean_f2, bits_per_key);
    let (table, table_mask) = build_open_hash_table(&clean_f2);
    let stream = Arc::clone(&state.stream);
    ensure_slice_len(
        &stream,
        &mut state.bufs.bloom_words,
        bloom.as_u32_words().len(),
    )?;
    ensure_slice_len(&stream, &mut state.bufs.f2_table_keys, table.len())?;
    if !bloom.as_u32_words().is_empty() {
        stream.memcpy_htod(bloom.as_u32_words(), &mut state.bufs.bloom_words)?;
    }
    stream.memcpy_htod(&table, &mut state.bufs.f2_table_keys)?;

    let num_blocks =
        u32::try_from(bloom.num_blocks()).map_err(|_| GpuError::DimensionOverflow("f2_bloom"))?;
    state.f2_cache = F2EpochCache {
        raw_input: f2_values.to_vec(),
        value_limit,
        bits_per_key,
        exact_f2,
        num_blocks,
        table_mask,
        valid: true,
    };
    Ok(true)
}

fn ensure_w_uploaded(
    state: &mut AffineGpuState,
    w_values: &[u64],
    value_limit: u64,
    bits_per_key: usize,
) -> Result<u32, GpuError> {
    if state.w_cache.matches(w_values, value_limit, bits_per_key) {
        return Ok(state.w_cache.num_blocks);
    }
    let mut exact_w: HashSet<u64, U64BuildHasher> =
        HashSet::with_capacity_and_hasher(w_values.len(), U64BuildHasher::default());
    let mut clean_w = Vec::with_capacity(w_values.len());
    for &w in w_values {
        if w >= 1 && w <= value_limit && exact_w.insert(w) {
            clean_w.push(w);
        }
    }
    if clean_w.is_empty() {
        state.w_cache = WBloomCache {
            raw_input: w_values.to_vec(),
            value_limit,
            bits_per_key,
            exact_w,
            num_blocks: 0,
            valid: true,
        };
        return Ok(0);
    }
    let bloom = BlockedBloomFilter::build(&clean_w, bits_per_key);
    let stream = Arc::clone(&state.stream);
    ensure_slice_len(
        &stream,
        &mut state.bufs.w_bloom_words,
        bloom.as_u32_words().len(),
    )?;
    if !bloom.as_u32_words().is_empty() {
        stream.memcpy_htod(bloom.as_u32_words(), &mut state.bufs.w_bloom_words)?;
    }
    let num_blocks =
        u32::try_from(bloom.num_blocks()).map_err(|_| GpuError::DimensionOverflow("w_bloom"))?;
    state.w_cache = WBloomCache {
        raw_input: w_values.to_vec(),
        value_limit,
        bits_per_key,
        exact_w,
        num_blocks,
        valid: true,
    };
    Ok(num_blocks)
}

#[allow(unsafe_code)]
fn launch_stage1_kernel(state: &AffineGpuState, params: &Stage1Launch) -> Result<(), DriverError> {
    let grid_x = params.num_u.div_ceil(KERNEL_THREADS).max(1);
    let grid_y = params.num_targets.min(MAX_GRID_Y as u32).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid_x, grid_y, 1),
        block_dim: (KERNEL_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = state.stream.launch_builder(&state.stage1_fn);
    builder
        .arg(&state.bufs.u_vals)
        .arg(&state.bufs.u_magics)
        .arg(&state.bufs.u_shifts)
        .arg(&params.num_u)
        .arg(&state.bufs.targets)
        .arg(&params.num_targets)
        .arg(&state.bufs.bloom_words)
        .arg(&params.num_blocks)
        .arg(&params.max_w_bits)
        .arg(&state.bufs.w_bloom_words)
        .arg(&params.w_num_blocks)
        .arg(&params.value_limit)
        .arg(&state.bufs.stage1_packed)
        .arg(&state.bufs.stage1_u)
        .arg(&state.bufs.stage1_count)
        .arg(&params.max_stage1);
    // SAFETY: Every pointer originates from a live `CudaSlice` in `state.bufs` with capacity >=
    // the scalar bounds (`num_u`, `num_targets`, `num_blocks * 8`, `w_num_blocks * 8`, `max_stage1`),
    // `w_bloom_words` is always non-empty even when `w_num_blocks == 0`, and argument types match
    // `affine_scan_stage1` in `kernels/affine_scan.cu`.
    unsafe { builder.launch(cfg)? };
    Ok(())
}

#[allow(unsafe_code)]
fn launch_stage2_kernel(state: &AffineGpuState, params: &Stage2Launch) -> Result<(), DriverError> {
    let grid_x = params.num_stage1.div_ceil(KERNEL_THREADS).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (KERNEL_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = state.stream.launch_builder(&state.stage2_fn);
    builder
        .arg(&state.bufs.stage1_packed)
        .arg(&state.bufs.stage1_u)
        .arg(&params.num_stage1)
        .arg(&state.bufs.u_vals)
        .arg(&state.bufs.u_magics)
        .arg(&state.bufs.u_shifts)
        .arg(&state.bufs.targets)
        .arg(&state.bufs.f2_table_keys)
        .arg(&params.table_mask)
        .arg(&params.value_limit)
        .arg(&state.bufs.hit_target_u_flags)
        .arg(&state.bufs.hit_v)
        .arg(&state.bufs.hit_w)
        .arg(&state.bufs.hit_count)
        .arg(&params.max_hits);
    // SAFETY: Every device pointer matches the verified capacity in `state.bufs` (`>= num_stage1`,
    // `>= table_mask + 1`, `hit_target_u_flags >= 2 * max_hits`, `hit_v/hit_w >= max_hits`).
    unsafe { builder.launch(cfg)? };
    Ok(())
}

fn ensure_slice_len<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    slice: &mut CudaSlice<T>,
    needed: usize,
) -> Result<(), DriverError> {
    if slice.len() < needed {
        *slice = stream.alloc_zeros::<T>(needed)?;
    }
    Ok(())
}

struct DeepRebuildBuffers {
    d_vals: CudaSlice<u64>,
    d_magics: CudaSlice<u64>,
    d_shifts: CudaSlice<u8>,
    d_bloom_words: CudaSlice<u32>,
    d_table_keys: CudaSlice<u64>,
    lat_left: CudaSlice<u64>,
    lat_right: CudaSlice<u64>,
    lat_op: CudaSlice<u32>,
    v_keep: CudaSlice<u64>,
    v_magics: CudaSlice<u64>,
    v_shifts: CudaSlice<u8>,
    y2_vals: CudaSlice<u64>,
    e1_bloom_words: CudaSlice<u32>,
    e1_table_keys: CudaSlice<u64>,
    hor_y2_idx: CudaSlice<u32>,
    hor_bc_packed: CudaSlice<u32>,
    hor_inv_packed: CudaSlice<u32>,
    hor_s: CudaSlice<u64>,
    hit_count: CudaSlice<u32>,
}

struct DeepHostScratch {
    count_u32: [u32; 1],
    lat_left: Vec<u64>,
    lat_right: Vec<u64>,
    lat_op: Vec<u32>,
    hor_y2_idx: Vec<u32>,
    hor_bc_packed: Vec<u32>,
    hor_inv_packed: Vec<u32>,
    hor_s: Vec<u64>,
}

impl DeepHostScratch {
    fn new(cap: usize) -> Self {
        Self {
            count_u32: [0u32; 1],
            lat_left: vec![0u64; cap],
            lat_right: vec![0u64; cap],
            lat_op: vec![0u32; cap],
            hor_y2_idx: vec![0u32; cap],
            hor_bc_packed: vec![0u32; cap],
            hor_inv_packed: vec![0u32; cap],
            hor_s: vec![0u64; cap],
        }
    }
}

struct D2EpochCache {
    subpool: Vec<u64>,
    value_limit: u64,
    max_e2_scan: usize,
    scratch: FrontierScratch,
    num_d_scan: u32,
    num_blocks: u32,
    table_mask: u32,
    valid: bool,
}

impl D2EpochCache {
    fn empty() -> Self {
        Self {
            subpool: Vec::new(),
            value_limit: 0,
            max_e2_scan: 0,
            scratch: FrontierScratch::with_capacity(4_096),
            num_d_scan: 0,
            num_blocks: 0,
            table_mask: 0,
            valid: false,
        }
    }
}

struct E1EpochCache {
    subpool: Vec<u64>,
    value_limit: u64,
    e1_map: hashbrown::HashMap<u64, crate::deep_rebuild::E1Origin, U64BuildHasher>,
    num_blocks: u32,
    table_mask: u32,
    valid: bool,
}

impl E1EpochCache {
    fn empty() -> Self {
        Self {
            subpool: Vec::new(),
            value_limit: 0,
            e1_map: hashbrown::HashMap::default(),
            num_blocks: 0,
            table_mask: 0,
            valid: false,
        }
    }
}

struct DeepGpuState {
    stream: Arc<CudaStream>,
    lateral_fn: CudaFunction,
    horner_fn: CudaFunction,
    bufs: DeepRebuildBuffers,
    host: DeepHostScratch,
    d2_cache: D2EpochCache,
    e1_cache: E1EpochCache,
}

struct LateralLaunch {
    num_d_scan: u32,
    target: u64,
    target_magic: u64,
    target_shift: u8,
    value_limit: u64,
    d_num_blocks: u32,
    d_table_mask: u32,
    max_hits: u32,
}

struct HornerLaunch {
    num_v: u32,
    num_y2: u32,
    value_limit: u64,
    e1_num_blocks: u32,
    e1_table_mask: u32,
    max_hits: u32,
}

/// Persistent GPU-accelerated `(2,2)` lateral split and Horner chain rebuilder (`--features cuda`).
pub struct CudaDeepRebuilder {
    /// Search budgets and enabled topologies.
    pub config: DeepRebuildConfig,
    /// Bloom filter bits per key for resident `D2` and `E1` filters.
    pub bits_per_key: usize,
    state: Mutex<DeepGpuState>,
}

impl CudaDeepRebuilder {
    /// Initializes CUDA context, deep-rebuild PTX module, and reusable device pools on `ordinal`.
    pub fn try_new(ordinal: usize, config: DeepRebuildConfig) -> Result<Self, GpuError> {
        let hit_cap = 256usize;
        let ctx = CudaContext::new(ordinal)?;
        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(DEEP_REBUILD_PTX_SOURCE))?;
        let lateral_fn = module.load_function("deep_rebuild_lateral_22")?;
        let horner_fn = module.load_function("deep_rebuild_horner")?;
        let bufs = DeepRebuildBuffers {
            d_vals: stream.alloc_zeros::<u64>(4_096)?,
            d_magics: stream.alloc_zeros::<u64>(4_096)?,
            d_shifts: stream.alloc_zeros::<u8>(4_096)?,
            d_bloom_words: stream.alloc_zeros::<u32>(4_096)?,
            d_table_keys: stream.alloc_zeros::<u64>(65_536)?,
            lat_left: stream.alloc_zeros::<u64>(hit_cap)?,
            lat_right: stream.alloc_zeros::<u64>(hit_cap)?,
            lat_op: stream.alloc_zeros::<u32>(hit_cap)?,
            v_keep: stream.alloc_zeros::<u64>(HORNER_MAX_SHARED_V)?,
            v_magics: stream.alloc_zeros::<u64>(HORNER_MAX_SHARED_V)?,
            v_shifts: stream.alloc_zeros::<u8>(HORNER_MAX_SHARED_V)?,
            y2_vals: stream.alloc_zeros::<u64>(1_024)?,
            e1_bloom_words: stream.alloc_zeros::<u32>(4_096)?,
            e1_table_keys: stream.alloc_zeros::<u64>(65_536)?,
            hor_y2_idx: stream.alloc_zeros::<u32>(hit_cap)?,
            hor_bc_packed: stream.alloc_zeros::<u32>(hit_cap)?,
            hor_inv_packed: stream.alloc_zeros::<u32>(hit_cap)?,
            hor_s: stream.alloc_zeros::<u64>(hit_cap)?,
            hit_count: stream.alloc_zeros::<u32>(1)?,
        };
        Ok(Self {
            config,
            bits_per_key: DEFAULT_BITS_PER_KEY,
            state: Mutex::new(DeepGpuState {
                stream,
                lateral_fn,
                horner_fn,
                bufs,
                host: DeepHostScratch::new(hit_cap),
                d2_cache: D2EpochCache::empty(),
                e1_cache: E1EpochCache::empty(),
            }),
        })
    }

    /// Runs GPU-accelerated `(2,2)` lateral split and Horner chain search, verifying every hit on CPU.
    pub fn try_rebuild(
        &self,
        v_keep: &[u64],
        target: u64,
        value_limit: u64,
        max_steps: usize,
    ) -> Result<Vec<DeepRebuildHit>, GpuError> {
        let max_legal = value_limit.min(MAX_DIVISOR_60);
        if target == 0
            || target > max_legal
            || max_steps == 0
            || v_keep.is_empty()
            || self.config.max_results == 0
            || v_keep.contains(&target)
        {
            return Ok(Vec::new());
        }
        let Some(target_rec) = Reciprocal60::new(target) else {
            return Ok(Vec::new());
        };

        let mut state = self.state.lock().map_err(|_| GpuError::MutexPoisoned)?;
        let mut hits = Vec::new();
        let mut seen_steps: HashSet<Vec<PathStep>> = HashSet::new();
        let mut emitted: HashSet<u64, U64BuildHasher> = HashSet::default();
        let mut step_buf: Vec<PathStep> = Vec::with_capacity(8);
        let max_hits_cap = state.host.lat_left.len();
        let max_hits_u32 =
            u32::try_from(max_hits_cap).map_err(|_| GpuError::DimensionOverflow("deep_hits"))?;

        let mut record = |kind: DeepRebuildKind, steps: Vec<PathStep>| {
            if !steps.is_empty()
                && steps.len() <= max_steps
                && verify_steps_from_vkeep(v_keep, &steps, target, value_limit, max_steps)
                && seen_steps.insert(steps.clone())
            {
                hits.push(DeepRebuildHit { kind, steps });
            }
        };

        if self.config.enable_lateral_22 {
            let subpool_22 =
                select_rebuild_subpool(v_keep, target, max_legal, self.config.max_pool_22);
            if !subpool_22.is_empty() {
                ensure_d2_uploaded(
                    &mut state,
                    &subpool_22,
                    value_limit,
                    self.config.max_e2_scan,
                    self.bits_per_key,
                )?;
                if let Some(loc) = state.d2_cache.scratch.lookup(target)
                    && loc.depth() > 0
                {
                    emitted.clear();
                    step_buf.clear();
                    if materialize_from_frontier(
                        &state.d2_cache.scratch,
                        target,
                        &mut emitted,
                        &mut step_buf,
                    ) {
                        record(DeepRebuildKind::Direct, step_buf.clone());
                    }
                }
                if max_steps >= 2 && state.d2_cache.num_d_scan > 0 {
                    {
                        let g = &mut *state;
                        g.stream.memset_zeros(&mut g.bufs.hit_count)?;
                    }
                    let lp = LateralLaunch {
                        num_d_scan: state.d2_cache.num_d_scan,
                        target,
                        target_magic: target_rec.magic,
                        target_shift: target_rec.shift,
                        value_limit,
                        d_num_blocks: state.d2_cache.num_blocks,
                        d_table_mask: state.d2_cache.table_mask,
                        max_hits: max_hits_u32,
                    };
                    launch_lateral_kernel(&state, &lp)?;
                    {
                        let g = &mut *state;
                        g.stream
                            .memcpy_dtoh(&g.bufs.hit_count, &mut g.host.count_u32)?;
                    }
                    let n_hits = (state.host.count_u32[0] as usize).min(max_hits_cap);
                    if n_hits > 0 {
                        let g = &mut *state;
                        let l_view = g.bufs.lat_left.slice(0..n_hits);
                        let r_view = g.bufs.lat_right.slice(0..n_hits);
                        let o_view = g.bufs.lat_op.slice(0..n_hits);
                        g.stream
                            .memcpy_dtoh(&l_view, &mut g.host.lat_left[..n_hits])?;
                        g.stream
                            .memcpy_dtoh(&r_view, &mut g.host.lat_right[..n_hits])?;
                        g.stream
                            .memcpy_dtoh(&o_view, &mut g.host.lat_op[..n_hits])?;
                        for i in 0..n_hits {
                            let left = state.host.lat_left[i];
                            let right = state.host.lat_right[i];
                            let op = match state.host.lat_op[i] {
                                0 => Op::Add,
                                1 => Op::Sub,
                                2 => Op::Mul,
                                3 => Op::Div,
                                _ => continue,
                            };
                            if checked_apply(op, left, right, value_limit) != Some(target) {
                                continue;
                            }
                            emitted.clear();
                            step_buf.clear();
                            if materialize_from_frontier(
                                &state.d2_cache.scratch,
                                left,
                                &mut emitted,
                                &mut step_buf,
                            ) && materialize_from_frontier(
                                &state.d2_cache.scratch,
                                right,
                                &mut emitted,
                                &mut step_buf,
                            ) {
                                step_buf.push(PathStep {
                                    op,
                                    left,
                                    right,
                                    out: target,
                                });
                                record(DeepRebuildKind::Lateral22, step_buf.clone());
                            }
                        }
                    }
                }
            }
        }

        if self.config.enable_horner && max_steps >= 2 {
            let cap_h = self.config.max_pool_horner.min(HORNER_MAX_SHARED_V);
            let subpool_h = select_rebuild_subpool(v_keep, target, max_legal, cap_h);
            if !subpool_h.is_empty() {
                ensure_e1_uploaded(&mut state, &subpool_h, value_limit, self.bits_per_key)?;
                let mut y2_entries: Vec<(bool, u32, u64, u64, u8)> = Vec::new();
                let mut seen_y2: HashSet<u64, U64BuildHasher> = HashSet::default();
                for &a in &subpool_h {
                    let (invs, cnt) = inverse_predecessors(target, a, value_limit);
                    for &(inv1, y2) in &invs[..cnt] {
                        if let Some(origin) = state.e1_cache.e1_map.get(&y2).copied() {
                            let mut steps = Vec::with_capacity(2);
                            if let crate::deep_rebuild::E1Origin::Step(stp) = origin {
                                steps.push(stp);
                            }
                            steps.push(forward_step_from_inv(inv1, y2, a, target));
                            record(DeepRebuildKind::Horner, steps);
                        }
                        if max_steps >= 3 && seen_y2.insert(y2) {
                            let exact_div = inv1 == 3 || inv1 == 5;
                            y2_entries.push((!exact_div, 64 - y2.leading_zeros(), y2, a, inv1));
                        }
                    }
                }
                if max_steps >= 3 && !y2_entries.is_empty() {
                    y2_entries.sort_unstable();
                    y2_entries.truncate(self.config.max_y2_expand);
                    let y2_host: Vec<u64> = y2_entries.iter().map(|e| e.2).collect();
                    let stream = Arc::clone(&state.stream);
                    ensure_slice_len(&stream, &mut state.bufs.y2_vals, y2_host.len())?;
                    stream.memcpy_htod(&y2_host, &mut state.bufs.y2_vals)?;
                    stream.memset_zeros(&mut state.bufs.hit_count)?;
                    let hp = HornerLaunch {
                        num_v: u32::try_from(subpool_h.len())
                            .map_err(|_| GpuError::DimensionOverflow("horner_v"))?,
                        num_y2: u32::try_from(y2_host.len())
                            .map_err(|_| GpuError::DimensionOverflow("horner_y2"))?,
                        value_limit,
                        e1_num_blocks: state.e1_cache.num_blocks,
                        e1_table_mask: state.e1_cache.table_mask,
                        max_hits: max_hits_u32,
                    };
                    launch_horner_kernel(&state, &hp)?;
                    {
                        let g = &mut *state;
                        stream.memcpy_dtoh(&g.bufs.hit_count, &mut g.host.count_u32)?;
                    }
                    let n_hits = (state.host.count_u32[0] as usize).min(max_hits_cap);
                    if n_hits > 0 {
                        let g = &mut *state;
                        let y2_view = g.bufs.hor_y2_idx.slice(0..n_hits);
                        let bc_view = g.bufs.hor_bc_packed.slice(0..n_hits);
                        let inv_view = g.bufs.hor_inv_packed.slice(0..n_hits);
                        let s_view = g.bufs.hor_s.slice(0..n_hits);
                        stream.memcpy_dtoh(&y2_view, &mut g.host.hor_y2_idx[..n_hits])?;
                        stream.memcpy_dtoh(&bc_view, &mut g.host.hor_bc_packed[..n_hits])?;
                        stream.memcpy_dtoh(&inv_view, &mut g.host.hor_inv_packed[..n_hits])?;
                        stream.memcpy_dtoh(&s_view, &mut g.host.hor_s[..n_hits])?;
                        for i in 0..n_hits {
                            let y2_idx = state.host.hor_y2_idx[i] as usize;
                            let bc = state.host.hor_bc_packed[i];
                            let packed_inv = state.host.hor_inv_packed[i];
                            let s_val = state.host.hor_s[i];
                            let b_idx = (bc >> 16) as usize;
                            let c_idx = bc & 0xFFFF;
                            let code2 = ((packed_inv >> 8) & 0xFF) as u8;
                            let code3 = (packed_inv & 0xFF) as u8;
                            let Some(&(_, _, y2_val, a_val, code1)) = y2_entries.get(y2_idx) else {
                                continue;
                            };
                            let Some(&b_val) = subpool_h.get(b_idx) else {
                                continue;
                            };
                            let Some(origin) = state.e1_cache.e1_map.get(&s_val).copied() else {
                                continue;
                            };
                            let mut steps = Vec::with_capacity(5);
                            if let crate::deep_rebuild::E1Origin::Step(stp) = origin {
                                steps.push(stp);
                            }
                            if c_idx == HORNER_NO_C_SENTINEL
                                && u32::from(code3) == HORNER_NO_INV3_SENTINEL
                            {
                                steps.push(forward_step_from_inv(code2, s_val, b_val, y2_val));
                                steps.push(forward_step_from_inv(code1, y2_val, a_val, target));
                            } else {
                                let Some(&c_val) = subpool_h.get(c_idx as usize) else {
                                    continue;
                                };
                                let cand_third = match code3 {
                                    0 => checked_apply(Op::Add, s_val, c_val, value_limit).map(
                                        |y1| (y1, forward_step_from_inv(code3, s_val, c_val, y1)),
                                    ),
                                    1 => checked_apply(Op::Sub, s_val, c_val, value_limit).map(
                                        |y1| (y1, forward_step_from_inv(code3, s_val, c_val, y1)),
                                    ),
                                    2 => checked_apply(Op::Sub, c_val, s_val, value_limit).map(
                                        |y1| (y1, forward_step_from_inv(code3, s_val, c_val, y1)),
                                    ),
                                    3 => checked_apply(Op::Mul, s_val, c_val, value_limit).map(
                                        |y1| (y1, forward_step_from_inv(code3, s_val, c_val, y1)),
                                    ),
                                    4 => checked_apply(Op::Div, s_val, c_val, value_limit).map(
                                        |y1| (y1, forward_step_from_inv(code3, s_val, c_val, y1)),
                                    ),
                                    5 => checked_apply(Op::Div, c_val, s_val, value_limit).map(
                                        |y1| (y1, forward_step_from_inv(code3, s_val, c_val, y1)),
                                    ),
                                    _ => None,
                                };
                                let Some((y1_val, stp3)) = cand_third else {
                                    continue;
                                };
                                steps.push(stp3);
                                steps.push(forward_step_from_inv(code2, y1_val, b_val, y2_val));
                                steps.push(forward_step_from_inv(code1, y2_val, a_val, target));
                            }
                            record(DeepRebuildKind::Horner, steps);
                        }
                    }
                }
            }
        }

        hits.sort_by_key(|h| (h.steps.len(), h.kind));
        hits.truncate(self.config.max_results);
        Ok(hits)
    }
}

fn ensure_d2_uploaded(
    state: &mut DeepGpuState,
    subpool_22: &[u64],
    value_limit: u64,
    max_e2_scan: usize,
    bits_per_key: usize,
) -> Result<(), GpuError> {
    if state.d2_cache.valid
        && state.d2_cache.value_limit == value_limit
        && state.d2_cache.max_e2_scan == max_e2_scan
        && state.d2_cache.subpool.as_slice() == subpool_22
    {
        return Ok(());
    }
    build_frontiers(subpool_22, value_limit, &mut state.d2_cache.scratch);
    let all_keys: Vec<u64> = state
        .d2_cache
        .scratch
        .val_map
        .keys()
        .copied()
        .filter(|&v| v >= 1 && v <= value_limit.min(MAX_DIVISOR_60))
        .collect();
    let scan_raw = collect_stratified_frontier(&state.d2_cache.scratch, max_e2_scan);
    let mut d_vals = Vec::with_capacity(scan_raw.len());
    let mut d_magics = Vec::with_capacity(scan_raw.len());
    let mut d_shifts = Vec::with_capacity(scan_raw.len());
    for v in scan_raw {
        if let Some(rec) = Reciprocal60::new(v) {
            d_vals.push(rec.divisor);
            d_magics.push(rec.magic);
            d_shifts.push(rec.shift);
        }
    }
    let bloom = BlockedBloomFilter::build(&all_keys, bits_per_key);
    let (table, table_mask) = build_open_hash_table(&all_keys);
    let stream = Arc::clone(&state.stream);
    ensure_slice_len(&stream, &mut state.bufs.d_vals, d_vals.len().max(1))?;
    ensure_slice_len(&stream, &mut state.bufs.d_magics, d_magics.len().max(1))?;
    ensure_slice_len(&stream, &mut state.bufs.d_shifts, d_shifts.len().max(1))?;
    ensure_slice_len(
        &stream,
        &mut state.bufs.d_bloom_words,
        bloom.as_u32_words().len().max(8),
    )?;
    ensure_slice_len(&stream, &mut state.bufs.d_table_keys, table.len())?;
    if !d_vals.is_empty() {
        stream.memcpy_htod(&d_vals, &mut state.bufs.d_vals)?;
        stream.memcpy_htod(&d_magics, &mut state.bufs.d_magics)?;
        stream.memcpy_htod(&d_shifts, &mut state.bufs.d_shifts)?;
    }
    if !bloom.as_u32_words().is_empty() {
        stream.memcpy_htod(bloom.as_u32_words(), &mut state.bufs.d_bloom_words)?;
    }
    stream.memcpy_htod(&table, &mut state.bufs.d_table_keys)?;

    state.d2_cache.subpool = subpool_22.to_vec();
    state.d2_cache.value_limit = value_limit;
    state.d2_cache.max_e2_scan = max_e2_scan;
    state.d2_cache.num_d_scan =
        u32::try_from(d_vals.len()).map_err(|_| GpuError::DimensionOverflow("d_scan"))?;
    state.d2_cache.num_blocks =
        u32::try_from(bloom.num_blocks()).map_err(|_| GpuError::DimensionOverflow("d_bloom"))?;
    state.d2_cache.table_mask = table_mask;
    state.d2_cache.valid = true;
    Ok(())
}

fn ensure_e1_uploaded(
    state: &mut DeepGpuState,
    subpool_h: &[u64],
    value_limit: u64,
    bits_per_key: usize,
) -> Result<(), GpuError> {
    if state.e1_cache.valid
        && state.e1_cache.value_limit == value_limit
        && state.e1_cache.subpool.as_slice() == subpool_h
    {
        return Ok(());
    }
    let e1_map = build_e1_map(subpool_h, value_limit);
    let e1_keys: Vec<u64> = e1_map.keys().copied().collect();
    let bloom = BlockedBloomFilter::build(&e1_keys, bits_per_key);
    let (table, table_mask) = build_open_hash_table(&e1_keys);

    let mut v_vals = Vec::with_capacity(subpool_h.len());
    let mut v_magics = Vec::with_capacity(subpool_h.len());
    let mut v_shifts = Vec::with_capacity(subpool_h.len());
    for &v in subpool_h {
        let rec = Reciprocal60::new(v).ok_or(GpuError::DimensionOverflow("horner_v"))?;
        v_vals.push(rec.divisor);
        v_magics.push(rec.magic);
        v_shifts.push(rec.shift);
    }

    let stream = Arc::clone(&state.stream);
    ensure_slice_len(&stream, &mut state.bufs.v_keep, v_vals.len().max(1))?;
    ensure_slice_len(&stream, &mut state.bufs.v_magics, v_magics.len().max(1))?;
    ensure_slice_len(&stream, &mut state.bufs.v_shifts, v_shifts.len().max(1))?;
    ensure_slice_len(
        &stream,
        &mut state.bufs.e1_bloom_words,
        bloom.as_u32_words().len().max(8),
    )?;
    ensure_slice_len(&stream, &mut state.bufs.e1_table_keys, table.len())?;
    stream.memcpy_htod(&v_vals, &mut state.bufs.v_keep)?;
    stream.memcpy_htod(&v_magics, &mut state.bufs.v_magics)?;
    stream.memcpy_htod(&v_shifts, &mut state.bufs.v_shifts)?;
    if !bloom.as_u32_words().is_empty() {
        stream.memcpy_htod(bloom.as_u32_words(), &mut state.bufs.e1_bloom_words)?;
    }
    stream.memcpy_htod(&table, &mut state.bufs.e1_table_keys)?;

    state.e1_cache.subpool = subpool_h.to_vec();
    state.e1_cache.value_limit = value_limit;
    state.e1_cache.e1_map = e1_map;
    state.e1_cache.num_blocks =
        u32::try_from(bloom.num_blocks()).map_err(|_| GpuError::DimensionOverflow("e1_bloom"))?;
    state.e1_cache.table_mask = table_mask;
    state.e1_cache.valid = true;
    Ok(())
}

#[allow(unsafe_code)]
fn launch_lateral_kernel(state: &DeepGpuState, params: &LateralLaunch) -> Result<(), DriverError> {
    let grid_x = params.num_d_scan.div_ceil(KERNEL_THREADS).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (KERNEL_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = state.stream.launch_builder(&state.lateral_fn);
    builder
        .arg(&state.bufs.d_vals)
        .arg(&state.bufs.d_magics)
        .arg(&state.bufs.d_shifts)
        .arg(&params.num_d_scan)
        .arg(&params.target)
        .arg(&params.target_magic)
        .arg(&params.target_shift)
        .arg(&params.value_limit)
        .arg(&state.bufs.d_bloom_words)
        .arg(&params.d_num_blocks)
        .arg(&state.bufs.d_table_keys)
        .arg(&params.d_table_mask)
        .arg(&state.bufs.lat_left)
        .arg(&state.bufs.lat_right)
        .arg(&state.bufs.lat_op)
        .arg(&state.bufs.hit_count)
        .arg(&params.max_hits);
    // SAFETY: Every pointer originates from a live `CudaSlice` in `state.bufs` with verified length
    // `>=` the scalar bounds (`num_d_scan`, `d_num_blocks * 8`, `d_table_mask + 1`, `max_hits`),
    // matching `deep_rebuild_lateral_22` in `kernels/deep_rebuild.cu`.
    unsafe { builder.launch(cfg)? };
    Ok(())
}

#[allow(unsafe_code)]
fn launch_horner_kernel(state: &DeepGpuState, params: &HornerLaunch) -> Result<(), DriverError> {
    let grid_x = params.num_v.max(1);
    let grid_y = params.num_y2.min(MAX_GRID_Y as u32).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid_x, grid_y, 1),
        block_dim: (KERNEL_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = state.stream.launch_builder(&state.horner_fn);
    builder
        .arg(&state.bufs.v_keep)
        .arg(&state.bufs.v_magics)
        .arg(&state.bufs.v_shifts)
        .arg(&params.num_v)
        .arg(&state.bufs.y2_vals)
        .arg(&params.num_y2)
        .arg(&params.value_limit)
        .arg(&state.bufs.e1_bloom_words)
        .arg(&params.e1_num_blocks)
        .arg(&state.bufs.e1_table_keys)
        .arg(&params.e1_table_mask)
        .arg(&state.bufs.hor_y2_idx)
        .arg(&state.bufs.hor_bc_packed)
        .arg(&state.bufs.hor_inv_packed)
        .arg(&state.bufs.hor_s)
        .arg(&state.bufs.hit_count)
        .arg(&params.max_hits);
    // SAFETY: Every pointer originates from a live `CudaSlice` in `state.bufs` with verified length
    // `>=` the scalar bounds (`num_v <= HORNER_MAX_SHARED_V`, `num_y2`, `e1_num_blocks * 8`,
    // `e1_table_mask + 1`, `max_hits`), matching `deep_rebuild_horner` in `kernels/deep_rebuild.cu`.
    unsafe { builder.launch(cfg)? };
    Ok(())
}
