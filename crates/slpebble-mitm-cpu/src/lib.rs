//! Layer 2 CPU Meet-in-the-Middle synthesis, factorization backward search, and bridge mining.

pub mod frontier;
pub mod scratch;
pub mod search;

pub use frontier::{b1_single, build_frontiers, collect_b1_into};
pub use scratch::{
    F1Entry, F2Entry, FrontierScratch, ScaleHistogram, SplitMixU64Hasher, TargetScratch,
    U64BuildHasher, ValLoc,
};
pub use search::{
    AffineFilter, AffineHit, AffineScanner, BatchSynthesisResult, BridgeVote, MitmConfig, PathStep,
    SynthesizedPath, search_batch, search_batch_parallel, search_target,
};

/// Touch core layer marker for workspace linkage.
#[must_use]
pub const fn core_layer() -> u8 {
    let _ = slpebble_core::MAX_REGS;
    slpebble_num::core_layer()
}
