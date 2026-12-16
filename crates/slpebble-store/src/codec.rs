//! Binary `rkyv` + `zstd` serialization codec for `ValueDag` snapshots.

use rkyv::util::AlignedVec;
use slpebble_core::ValueDag;

use crate::StoreError;

/// Serializes and compresses a [`ValueDag`] using `rkyv` 0.8 and `zstd` level 3.
pub fn encode_dag(dag: &ValueDag) -> Result<Vec<u8>, StoreError> {
    let raw = rkyv::to_bytes::<rkyv::rancor::Error>(dag)
        .map_err(|e| StoreError::Codec(format!("rkyv serialize: {e}")))?;
    let compressed = zstd::encode_all(raw.as_slice(), 3)
        .map_err(|e| StoreError::Codec(format!("zstd compress: {e}")))?;
    Ok(compressed)
}

/// Decompresses and validates a [`ValueDag`] snapshot into an aligned buffer.
pub fn decode_dag(blob: &[u8]) -> Result<ValueDag, StoreError> {
    let raw =
        zstd::decode_all(blob).map_err(|e| StoreError::Codec(format!("zstd decompress: {e}")))?;
    let mut aligned: AlignedVec<16> = AlignedVec::with_capacity(raw.len());
    aligned.extend_from_slice(&raw);
    let dag = rkyv::from_bytes::<ValueDag, rkyv::rancor::Error>(&aligned)
        .map_err(|e| StoreError::Codec(format!("rkyv deserialize: {e}")))?;
    Ok(dag)
}
