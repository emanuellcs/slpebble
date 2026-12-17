//! Feature-gated NVIDIA CUDA affine cofactor scanner using `cudarc` and precompiled PTX.

use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use hashbrown::HashSet;
use slpebble_core::zobrist::splitmix64;
use slpebble_core::{Op, checked_apply};
use slpebble_mitm_cpu::{AffineHit, AffineScanner, U64BuildHasher};

use crate::bloom::{BlockedBloomFilter, DEFAULT_BITS_PER_KEY};
use crate::reciprocal::{MAX_DIVISOR_60, Reciprocal60};

const PTX_SOURCE: &str = include_str!(env!("SLPEBBLE_AFFINE_PTX"));
const STAGE1_THREADS: u32 = 256;

struct DeviceBuffers {
    u_vals: CudaSlice<u64>,
    u_magics: CudaSlice<u64>,
    u_shifts: CudaSlice<u8>,
    targets: CudaSlice<u64>,
    bloom_words: CudaSlice<u32>,
    f2_table_keys: CudaSlice<u64>,
    stage1_packed: CudaSlice<u32>,
    stage1_u: CudaSlice<u32>,
    stage1_count: CudaSlice<u32>,
    hit_target_u_flags: CudaSlice<u32>,
    hit_v: CudaSlice<u64>,
    hit_w: CudaSlice<u64>,
    hit_count: CudaSlice<u32>,
}

struct GpuState {
    stream: Arc<CudaStream>,
    stage1_fn: CudaFunction,
    stage2_fn: CudaFunction,
    bufs: DeviceBuffers,
}

/// Persistent GPU-accelerated 60-bit reciprocal affine scanner (`--features cuda`).
pub struct CudaAffineScanner {
    /// Bloom bits allocated per `F2(P)` key in Stage 1 (`DEFAULT_BITS_PER_KEY = 28`).
    pub bits_per_key: usize,
    state: Mutex<GpuState>,
}

impl CudaAffineScanner {
    /// Initializes persistent CUDA context, module, and scratch device pools on `ordinal`.
    pub fn try_new(ordinal: usize) -> Result<Self, cudarc::driver::DriverError> {
        let ctx = CtxInit::init(ordinal)?;
        let bufs = DeviceBuffers {
            u_vals: ctx.stream.alloc_zeros::<u64>(4_096)?,
            u_magics: ctx.stream.alloc_zeros::<u64>(4_096)?,
            u_shifts: ctx.stream.alloc_zeros::<u8>(4_096)?,
            targets: ctx.stream.alloc_zeros::<u64>(256)?,
            bloom_words: ctx.stream.alloc_zeros::<u32>(65_536)?,
            f2_table_keys: ctx.stream.alloc_zeros::<u64>(1_048_576)?,
            stage1_packed: ctx.stream.alloc_zeros::<u32>(65_536)?,
            stage1_u: ctx.stream.alloc_zeros::<u32>(65_536)?,
            stage1_count: ctx.stream.alloc_zeros::<u32>(1)?,
            hit_target_u_flags: ctx.stream.alloc_zeros::<u32>(4_096)?,
            hit_v: ctx.stream.alloc_zeros::<u64>(2_048)?,
            hit_w: ctx.stream.alloc_zeros::<u64>(2_048)?,
            hit_count: ctx.stream.alloc_zeros::<u32>(1)?,
        };
        Ok(Self {
            bits_per_key: DEFAULT_BITS_PER_KEY,
            state: Mutex::new(GpuState {
                stream: ctx.stream,
                stage1_fn: ctx.stage1_fn,
                stage2_fn: ctx.stage2_fn,
                bufs,
            }),
        })
    }
}

struct CtxInit {
    stream: Arc<CudaStream>,
    stage1_fn: CudaFunction,
    stage2_fn: CudaFunction,
}

impl CtxInit {
    fn init(ordinal: usize) -> Result<Self, cudarc::driver::DriverError> {
        let ctx = CudaContext::new(ordinal)?;
        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(PTX_SOURCE))?;
        let stage1_fn = module.load_function("affine_scan_stage1")?;
        let stage2_fn = module.load_function("affine_scan_stage2")?;
        Ok(Self {
            stream,
            stage1_fn,
            stage2_fn,
        })
    }
}

#[allow(unsafe_code)]
fn launch_stage1_kernel(
    state: &GpuState,
    num_u: u32,
    num_targets: u32,
    num_blocks: u32,
    value_limit: u64,
    max_stage1: u32,
) -> Result<(), cudarc::driver::DriverError> {
    let grid = num_u.div_ceil(STAGE1_THREADS).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (STAGE1_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = state.stream.launch_builder(&state.stage1_fn);
    builder
        .arg(&state.bufs.u_vals)
        .arg(&state.bufs.u_magics)
        .arg(&state.bufs.u_shifts)
        .arg(&num_u)
        .arg(&state.bufs.targets)
        .arg(&num_targets)
        .arg(&state.bufs.bloom_words)
        .arg(&num_blocks)
        .arg(&value_limit)
        .arg(&state.bufs.stage1_packed)
        .arg(&state.bufs.stage1_u)
        .arg(&state.bufs.stage1_count)
        .arg(&max_stage1);
    // SAFETY: Every pointer argument originates from a live `CudaSlice` in `state.bufs` of length
    // >= the scalar bounds (`num_u`, `num_targets`, `num_blocks * 8`, `max_stage1`), kernel types
    // match `affine_scan_stage1` in `kernels/affine_scan.cu`, and `stage1_count` is length 1.
    unsafe { builder.launch(cfg)? };
    Ok(())
}

#[allow(unsafe_code)]
fn launch_stage2_kernel(
    state: &GpuState,
    num_stage1: u32,
    table_mask: u32,
    value_limit: u64,
    max_hits: u32,
) -> Result<(), cudarc::driver::DriverError> {
    let grid = num_stage1.div_ceil(STAGE1_THREADS).max(1);
    let cfg = LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (STAGE1_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut builder = state.stream.launch_builder(&state.stage2_fn);
    builder
        .arg(&state.bufs.stage1_packed)
        .arg(&state.bufs.stage1_u)
        .arg(&num_stage1)
        .arg(&state.bufs.u_vals)
        .arg(&state.bufs.u_magics)
        .arg(&state.bufs.u_shifts)
        .arg(&state.bufs.targets)
        .arg(&state.bufs.f2_table_keys)
        .arg(&table_mask)
        .arg(&value_limit)
        .arg(&state.bufs.hit_target_u_flags)
        .arg(&state.bufs.hit_v)
        .arg(&state.bufs.hit_w)
        .arg(&state.bufs.hit_count)
        .arg(&max_hits);
    // SAFETY: Every device pointer matches the verified capacity in `state.bufs` (`>= num_stage1`,
    // `>= table_mask + 1`, `hit_target_u_flags >= 2 * max_hits`, `hit_v/hit_w >= max_hits`).
    unsafe { builder.launch(cfg)? };
    Ok(())
}

fn ensure_slice_len<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    slice: &mut CudaSlice<T>,
    needed: usize,
) -> Result<(), cudarc::driver::DriverError> {
    if slice.len() < needed {
        *slice = stream.alloc_zeros::<T>(needed)?;
    }
    Ok(())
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
            return Vec::new();
        }

        let bloom = BlockedBloomFilter::build(&clean_f2, self.bits_per_key);
        let table_size = (clean_f2.len().saturating_mul(2))
            .next_power_of_two()
            .max(64);
        let table_mask = (table_size - 1) as u32;
        let mut f2_table = vec![0u64; table_size];
        for &val in &clean_f2 {
            let mut slot = (splitmix64(val) as usize) & (table_size - 1);
            while f2_table[slot] != 0 {
                slot = (slot + 1) & (table_size - 1);
            }
            f2_table[slot] = val;
        }

        let max_stage1 = u_vals
            .len()
            .saturating_mul(clean_targets.len())
            .saturating_mul(2)
            .clamp(1_024, 2_000_000);
        let capped_hits = max_hits.min(65_536);

        let Ok(mut state) = self.state.lock() else {
            return Vec::new();
        };

        let gpu_res: Result<Vec<AffineHit>, cudarc::driver::DriverError> = (|| {
            let stream = Arc::clone(&state.stream);
            ensure_slice_len(&stream, &mut state.bufs.u_vals, u_vals.len())?;
            ensure_slice_len(&stream, &mut state.bufs.u_magics, u_magics.len())?;
            ensure_slice_len(&stream, &mut state.bufs.u_shifts, u_shifts.len())?;
            ensure_slice_len(&stream, &mut state.bufs.targets, clean_targets.len())?;
            ensure_slice_len(
                &stream,
                &mut state.bufs.bloom_words,
                bloom.as_u32_words().len(),
            )?;
            ensure_slice_len(&stream, &mut state.bufs.f2_table_keys, f2_table.len())?;
            ensure_slice_len(&stream, &mut state.bufs.stage1_packed, max_stage1)?;
            ensure_slice_len(&stream, &mut state.bufs.stage1_u, max_stage1)?;
            ensure_slice_len(&stream, &mut state.bufs.hit_target_u_flags, capped_hits * 2)?;
            ensure_slice_len(&stream, &mut state.bufs.hit_v, capped_hits)?;
            ensure_slice_len(&stream, &mut state.bufs.hit_w, capped_hits)?;

            stream.memcpy_htod(&u_vals, &mut state.bufs.u_vals)?;
            stream.memcpy_htod(&u_magics, &mut state.bufs.u_magics)?;
            stream.memcpy_htod(&u_shifts, &mut state.bufs.u_shifts)?;
            stream.memcpy_htod(&clean_targets, &mut state.bufs.targets)?;
            if !bloom.as_u32_words().is_empty() {
                stream.memcpy_htod(bloom.as_u32_words(), &mut state.bufs.bloom_words)?;
            }
            stream.memcpy_htod(&f2_table, &mut state.bufs.f2_table_keys)?;
            stream.memset_zeros(&mut state.bufs.stage1_count)?;
            stream.memset_zeros(&mut state.bufs.hit_count)?;

            launch_stage1_kernel(
                &state,
                u_vals.len() as u32,
                clean_targets.len() as u32,
                bloom.num_blocks() as u32,
                value_limit,
                max_stage1 as u32,
            )?;

            let count_host = stream.clone_dtoh(&state.bufs.stage1_count)?;
            let num_stage1 = (count_host[0] as usize).min(max_stage1);
            if num_stage1 == 0 {
                return Ok(Vec::new());
            }

            launch_stage2_kernel(
                &state,
                num_stage1 as u32,
                table_mask,
                value_limit,
                capped_hits as u32,
            )?;

            let hit_count_host = stream.clone_dtoh(&state.bufs.hit_count)?;
            let num_hits = (hit_count_host[0] as usize).min(capped_hits);
            if num_hits == 0 {
                return Ok(Vec::new());
            }

            let packed_hits = stream.clone_dtoh(&state.bufs.hit_target_u_flags)?;
            let vs = stream.clone_dtoh(&state.bufs.hit_v)?;
            let ws = stream.clone_dtoh(&state.bufs.hit_w)?;

            // Re-verify every GPU hit on CPU using checked_apply before admission.
            let mut verified = Vec::with_capacity(num_hits);
            for slot in 0..num_hits {
                let packed0 = packed_hits[slot * 2];
                let u_idx = packed_hits[slot * 2 + 1] as usize;
                let ti = (packed0 >> 2) as usize;
                let flags = packed0 & 3;
                let v = vs[slot];
                let w = ws[slot];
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
                if legal && exact_f2.contains(&v) {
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
        })();

        gpu_res.unwrap_or_default()
    }
}
