//! Layer 4 CLI orchestrator, floor calibrator, and 3-queue Thompson Sampling campaign driver.

/// Placeholder crate marker replaced in Milestones 1, 3, and 7.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = (
        slpebble_core::LAYER,
        slpebble_pebble::core_layer(),
        slpebble_num::core_layer(),
        slpebble_mitm_cpu::core_layer(),
        slpebble_mitm_gpu::cuda_compiled(),
        slpebble_construct::core_layer(),
        slpebble_cpsat::ortools_enabled(),
        slpebble_lns::core_layer(),
        slpebble_store::core_layer(),
    );
    slpebble_core::LAYER
}
