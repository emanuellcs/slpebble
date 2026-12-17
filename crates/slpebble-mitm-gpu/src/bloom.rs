//! 32-byte L2 cache-sector blocked Bloom filter matching CUDA `bloom_contains_dev` bit-for-bit.

use slpebble_core::zobrist::splitmix64;

/// Number of `u32` words per 32-byte cache-sector Bloom block (`8 * 32 = 256` bits).
pub const BLOCK_WORDS: usize = 8;
/// Default bits allocated per key (~`1.5e-5` FPR with 8 lane probes per 256-bit block).
pub const DEFAULT_BITS_PER_KEY: usize = 28;

/// Cache-sector blocked Bloom filter backed by flat `u32` words for zero-copy GPU upload.
#[derive(Clone, Debug)]
pub struct BlockedBloomFilter {
    words: Vec<u32>,
    num_blocks: usize,
}

impl BlockedBloomFilter {
    /// Builds a blocked Bloom filter populated with all positive entries from `keys`.
    #[must_use]
    pub fn build(keys: &[u64], bits_per_key: usize) -> Self {
        if keys.is_empty() {
            return Self {
                words: Vec::new(),
                num_blocks: 0,
            };
        }
        let bpk = bits_per_key.max(16);
        let num_blocks = (keys.len().saturating_mul(bpk)).div_ceil(256).max(1);
        let mut words = vec![0u32; num_blocks * BLOCK_WORDS];

        for &val in keys {
            let h1 = splitmix64(val);
            let h2 = splitmix64(val ^ 0x9E37_79B9_7F4A_7C15);
            let block_idx = (((h2 >> 32) * (num_blocks as u64)) >> 32) as usize;
            let base = block_idx * BLOCK_WORDS;

            for lane in 0..BLOCK_WORDS {
                let bit = if lane < 6 {
                    ((h1 >> (lane * 5)) & 31) as u32
                } else {
                    ((h2 >> ((lane - 6) * 5)) & 31) as u32
                };
                words[base + lane] |= 1u32 << bit;
            }
        }

        Self { words, num_blocks }
    }

    /// Queries membership in the 32-byte sector-aligned block assigned to `val`.
    #[inline]
    #[must_use]
    pub fn contains(&self, val: u64) -> bool {
        if self.num_blocks == 0 {
            return false;
        }
        let h1 = splitmix64(val);
        let h2 = splitmix64(val ^ 0x9E37_79B9_7F4A_7C15);
        let block_idx = (((h2 >> 32) * (self.num_blocks as u64)) >> 32) as usize;
        let base = block_idx * BLOCK_WORDS;

        for lane in 0..BLOCK_WORDS {
            let bit = if lane < 6 {
                ((h1 >> (lane * 5)) & 31) as u32
            } else {
                ((h2 >> ((lane - 6) * 5)) & 31) as u32
            };
            if (self.words[base + lane] & (1u32 << bit)) == 0 {
                return false;
            }
        }
        true
    }

    /// Number of 256-bit cache-sector blocks allocated.
    #[inline]
    #[must_use]
    pub const fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Flat read-only `u32` word slice uploaded verbatim to GPU VRAM.
    #[inline]
    #[must_use]
    pub fn as_u32_words(&self) -> &[u32] {
        &self.words
    }
}
