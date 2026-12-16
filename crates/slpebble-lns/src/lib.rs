//! Layer 3 memetic Large Neighborhood Search operators, SA plateau walker, and Elite Archive.

/// Placeholder crate marker replaced in Milestone 5.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = (
        slpebble_core::LAYER,
        slpebble_pebble::core_layer(),
        slpebble_mitm_cpu::core_layer(),
        slpebble_cpsat::ortools_enabled(),
    );
    slpebble_core::LAYER
}
