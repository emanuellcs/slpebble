//! Layer 2 Granlund-Montgomery 60-bit reciprocal scanner, blocked Bloom filter, deep-rebuild
//! engines (`(2,2)` lateral split and Horner chains), and CUDA PTX bridge.

pub mod bloom;
pub mod cpu_scan;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod deep_rebuild;
pub mod hot_f3;
pub mod reciprocal;

pub use bloom::{BLOCK_WORDS, BlockedBloomFilter, DEFAULT_BITS_PER_KEY};
pub use cpu_scan::CpuAffineScanner;
#[cfg(feature = "cuda")]
pub use cuda::{CudaAffineScanner, CudaDeepRebuilder, GpuError};
pub use deep_rebuild::{
    CpuDeepRebuilder, DeepRebuildConfig, DeepRebuildHit, DeepRebuildKind, build_open_hash_table,
    forward_step_from_inv, inverse_predecessors, select_rebuild_subpool,
};
pub use hot_f3::{HotEntry, select_hot_f3, select_hot_f3_entries};
pub use reciprocal::{MAX_DIVISOR_60, Reciprocal60};

/// Returns `true` when compiled with NVIDIA CUDA PTX support (`--features cuda`).
#[must_use]
pub const fn cuda_compiled() -> bool {
    let _ = (slpebble_core::MAX_REGS, slpebble_mitm_cpu::core_layer());
    cfg!(feature = "cuda")
}
