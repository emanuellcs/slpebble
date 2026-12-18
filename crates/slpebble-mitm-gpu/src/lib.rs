//! Layer 2 Granlund-Montgomery 60-bit reciprocal scanner, blocked Bloom filter, and CUDA PTX bridge.

pub mod bloom;
pub mod cpu_scan;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod hot_f3;
pub mod reciprocal;

pub use bloom::{BLOCK_WORDS, BlockedBloomFilter, DEFAULT_BITS_PER_KEY};
pub use cpu_scan::CpuAffineScanner;
#[cfg(feature = "cuda")]
pub use cuda::CudaAffineScanner;
pub use hot_f3::{HotEntry, select_hot_f3, select_hot_f3_entries};
pub use reciprocal::{MAX_DIVISOR_60, Reciprocal60};

/// Returns `true` when compiled with NVIDIA CUDA PTX support (`--features cuda`).
#[must_use]
pub const fn cuda_compiled() -> bool {
    let _ = (slpebble_core::MAX_REGS, slpebble_mitm_cpu::core_layer());
    cfg!(feature = "cuda")
}
