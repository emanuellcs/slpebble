//! Layer 0 read-before-write dominance-collapsed pebbling and register coloring.

/// Returns the core layer identifier linked from `slpebble-core`.
#[must_use]
pub const fn core_layer() -> u8 {
    slpebble_core::LAYER
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn links_core() {
        assert_eq!(core_layer(), 0);
    }
}
