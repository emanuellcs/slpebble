//! Zero-allocation thread-local scratch buffers and compact frontier entries for CPU MITM.

use core::hash::{BuildHasherDefault, Hasher};

use hashbrown::HashMap;
use slpebble_core::Op;
use slpebble_core::zobrist::splitmix64;

const TAG_SHIFT: u32 = 30;
const IDX_MASK: u32 = (1u32 << TAG_SHIFT) - 1;
const TAG_POOL: u32 = 0;
const TAG_F1: u32 = 1;
const TAG_F2: u32 = 2;

/// Deterministic fast integer hasher backed by `SplitMix64` for `u64` frontier keys.
#[derive(Clone, Copy, Default)]
pub struct SplitMixU64Hasher(u64);

impl Hasher for SplitMixU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut state = self.0;
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            state = splitmix64(state ^ u64::from_le_bytes(buf));
        }
        self.0 = state;
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = splitmix64(self.0 ^ value);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Deterministic `BuildHasher` for `u64` keys in frontier tables.
pub type U64BuildHasher = BuildHasherDefault<SplitMixU64Hasher>;

/// Bit-length occupancy histogram across values present in `F0 U F1 U F2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleHistogram {
    /// Count of distinct reachable values per bit-length bucket `0..64`.
    pub buckets: [u32; 64],
}

impl Default for ScaleHistogram {
    fn default() -> Self {
        Self { buckets: [0; 64] }
    }
}

impl ScaleHistogram {
    /// Clears all bit-length bucket counts.
    #[inline]
    pub fn clear(&mut self) {
        self.buckets.fill(0);
    }

    /// Maps `val` to its bit-length bucket index in `0..=63`.
    #[inline]
    #[must_use]
    pub const fn bucket_of(val: u64) -> usize {
        if val == 0 {
            0
        } else {
            let bits = 64 - val.leading_zeros();
            if bits > 63 { 63 } else { bits as usize }
        }
    }

    /// Increments the occupancy bucket corresponding to `val`.
    #[inline]
    pub fn record(&mut self, val: u64) {
        self.buckets[Self::bucket_of(val)] += 1;
    }

    /// Returns `true` when no `F0..F2` value currently populates `val`'s bit-length bucket.
    #[inline]
    #[must_use]
    pub const fn is_empty_bucket(&self, val: u64) -> bool {
        self.buckets[Self::bucket_of(val)] == 0
    }
}

/// Depth-1 value synthesized directly from two pool elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F1Entry {
    /// Value produced by applying `op` to `(left_val, right_val)`.
    pub val: u64,
    /// Left operand in `F0`.
    pub left_val: u64,
    /// Right operand in `F0`.
    pub right_val: u64,
    /// Arithmetic operator applied to produce `val`.
    pub op: Op,
}

/// Depth-2 value synthesized from one `F1` parent and either a pool value or the parent itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F2Entry {
    /// Value produced at depth 2.
    pub val: u64,
    /// Index into `FrontierScratch::f1` for the depth-1 parent.
    pub parent_f1_idx: u32,
    /// Second operand value (equals `f1[parent_f1_idx].val` when `self_op` is `true`).
    pub other_val: u64,
    /// Arithmetic operator applied to produce `val`.
    pub op: Op,
    /// `true` when the depth-1 parent is the left operand.
    pub parent_is_left: bool,
    /// `true` when both operands are the depth-1 parent (`x + x` or `x * x`).
    pub self_op: bool,
}

/// Location of a value in `F0`, `F1`, or `F2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValLoc {
    /// Index into `FrontierScratch::sorted_pool`.
    Pool(u32),
    /// Index into `FrontierScratch::f1`.
    F1(u32),
    /// Index into `FrontierScratch::f2`.
    F2(u32),
}

impl ValLoc {
    /// Depth (in steps from `F0`) of the stored value.
    #[inline]
    #[must_use]
    pub const fn depth(self) -> u8 {
        match self {
            Self::Pool(_) => 0,
            Self::F1(_) => 1,
            Self::F2(_) => 2,
        }
    }
}

#[inline]
pub(crate) const fn encode_pool(idx: u32) -> u32 {
    (TAG_POOL << TAG_SHIFT) | (idx & IDX_MASK)
}

#[inline]
pub(crate) const fn encode_f1(idx: u32) -> u32 {
    (TAG_F1 << TAG_SHIFT) | (idx & IDX_MASK)
}

#[inline]
pub(crate) const fn encode_f2(idx: u32) -> u32 {
    (TAG_F2 << TAG_SHIFT) | (idx & IDX_MASK)
}

#[inline]
pub(crate) const fn decode_loc(tag: u32) -> ValLoc {
    let idx = tag & IDX_MASK;
    match tag >> TAG_SHIFT {
        TAG_POOL => ValLoc::Pool(idx),
        TAG_F1 => ValLoc::F1(idx),
        _ => ValLoc::F2(idx),
    }
}

/// Reusable workspace storing deduplicated depth `0..=2` forward frontiers from a pool `P`.
#[derive(Clone, Debug)]
pub struct FrontierScratch {
    /// Sorted unique positive pool values `<= value_limit`.
    pub sorted_pool: Vec<u64>,
    /// Depth-1 frontier values.
    pub f1: Vec<F1Entry>,
    /// Depth-2 frontier values.
    pub f2: Vec<F2Entry>,
    /// Optional sorted unique depth-2 values built on demand via [`Self::ensure_f2_sorted`].
    pub f2_sorted: Vec<u64>,
    /// Single unified hash index mapping each reachable value to its tagged `ValLoc`.
    pub val_map: HashMap<u64, u32, U64BuildHasher>,
    /// Bit-length occupancy summary across `F0..F2`.
    pub histogram: ScaleHistogram,
    /// Bit-length occupancy summary across `F0` (initial pool) alone.
    pub pool_histogram: ScaleHistogram,
    /// Upper arithmetic bound used when the frontier was built.
    pub value_limit: u64,
}

impl Default for FrontierScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl FrontierScratch {
    /// Allocates a frontier buffer pre-sized for pools of up to ~48 elements without steady-state resizing.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sorted_pool: Vec::with_capacity(64),
            f1: Vec::with_capacity(4_096),
            f2: Vec::with_capacity(350_000),
            f2_sorted: Vec::with_capacity(350_000),
            val_map: HashMap::with_capacity_and_hasher(750_000, U64BuildHasher::default()),
            histogram: ScaleHistogram::default(),
            pool_histogram: ScaleHistogram::default(),
            value_limit: 0,
        }
    }

    /// Allocates a lightweight frontier buffer suited for small unit tests and tight sub-pools.
    #[must_use]
    pub fn with_capacity(map_cap: usize) -> Self {
        Self {
            sorted_pool: Vec::with_capacity(64),
            f1: Vec::with_capacity(map_cap.min(4_096)),
            f2: Vec::with_capacity(map_cap),
            f2_sorted: Vec::with_capacity(map_cap),
            val_map: HashMap::with_capacity_and_hasher(map_cap, U64BuildHasher::default()),
            histogram: ScaleHistogram::default(),
            pool_histogram: ScaleHistogram::default(),
            value_limit: 0,
        }
    }

    /// Populates sorted ascending `f2_sorted` from `f2` if not yet built for the current frontier.
    pub fn ensure_f2_sorted(&mut self) {
        if self.f2_sorted.is_empty() && !self.f2.is_empty() {
            self.f2_sorted.extend(self.f2.iter().map(|entry| entry.val));
            self.f2_sorted.sort_unstable();
        }
    }

    /// Looks up `val` in `F0 U F1 U F2`.
    #[inline]
    #[must_use]
    pub fn lookup(&self, val: u64) -> Option<ValLoc> {
        self.val_map.get(&val).copied().map(decode_loc)
    }

    /// Returns `true` when `val` is already present in `F0`.
    #[inline]
    #[must_use]
    pub fn is_in_pool(&self, val: u64) -> bool {
        matches!(self.lookup(val), Some(ValLoc::Pool(_)))
    }
}

/// Per-target reusable scratch buffers for factorization, divisors, and `B1` pre-images.
#[derive(Clone, Debug)]
pub struct TargetScratch {
    /// Reused prime factorization buffer `(prime, exponent)`.
    pub factors: Vec<(u64, u8)>,
    /// Reused odd-factor stack for `factor_into`.
    pub factor_scratch: Vec<u64>,
    /// Reused divisor list buffer.
    pub divisors: Vec<u64>,
    /// Reused 1-step backward pre-image buffer `B1(x, P)`.
    pub b1_buf: Vec<u64>,
}

impl Default for TargetScratch {
    fn default() -> Self {
        Self {
            factors: Vec::with_capacity(16),
            factor_scratch: Vec::with_capacity(16),
            divisors: Vec::with_capacity(2_048),
            b1_buf: Vec::with_capacity(256),
        }
    }
}
