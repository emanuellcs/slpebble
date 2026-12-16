//! Crash-safe SQLite WAL archive, compressed DAG snapshots, and CSV submission exporter.

/// Placeholder crate marker replaced in Milestone 1.
#[must_use]
pub const fn core_layer() -> u8 {
    slpebble_core::LAYER
}
