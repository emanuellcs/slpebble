//! Layer 2 Granlund-Montgomery reciprocal scanner, blocked Bloom filter, and CUDA PTX bridge.

/// Placeholder crate marker replaced in Milestone 6.
#[must_use]
pub const fn cuda_compiled() -> bool {
    let _ = (slpebble_core::MAX_REGS, slpebble_mitm_cpu::core_layer());
    cfg!(feature = "cuda")
}
