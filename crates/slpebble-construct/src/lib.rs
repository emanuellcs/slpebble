//! Layer 1 algebraic fingerprinter and Solvers A through E.

/// Placeholder crate marker replaced in Milestone 3.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = (
        slpebble_core::MAX_REGS,
        slpebble_pebble::PebbleResult::is_feasible,
        slpebble_num::core_layer(),
        slpebble_mitm_cpu::core_layer(),
        slpebble_mitm_gpu::cuda_compiled(),
        slpebble_cpsat::ortools_enabled(),
    );
    0
}
