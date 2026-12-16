//! Layer 0 trusted arithmetic core, canonical SSA Value-DAG, and replay verifier.

/// Placeholder crate marker replaced in Milestone 1.
pub const LAYER: u8 = 0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_layer() {
        assert_eq!(LAYER, 0);
    }
}
