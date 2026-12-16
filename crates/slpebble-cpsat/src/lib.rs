//! Exact Steiner-DAG hypergraph recombiner, VASC exact solver, and tiny certifier.

/// Placeholder crate marker replaced in Milestone 4.
#[must_use]
pub const fn ortools_enabled() -> bool {
    let _ = slpebble_core::LAYER + slpebble_pebble::core_layer() + slpebble_num::core_layer();
    cfg!(feature = "ortools")
}
