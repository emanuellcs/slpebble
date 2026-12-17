//! Binary `rkyv` + `zstd` serialization codec for `ValueDag` snapshots.

use std::io::Read;

use rkyv::util::AlignedVec;
use slpebble_core::ValueDag;

use crate::StoreError;

const MAX_DECODED_DAG_BYTES: u64 = 16 * 1024 * 1024;

/// Serializes and compresses a [`ValueDag`] using `rkyv` 0.8 and `zstd` level 3.
pub fn encode_dag(dag: &ValueDag) -> Result<Vec<u8>, StoreError> {
    let raw = rkyv::to_bytes::<rkyv::rancor::Error>(dag)
        .map_err(|e| StoreError::Codec(format!("rkyv serialize: {e}")))?;
    let compressed = zstd::encode_all(raw.as_slice(), 3)
        .map_err(|e| StoreError::Codec(format!("zstd compress: {e}")))?;
    Ok(compressed)
}

/// Decompresses and validates a [`ValueDag`] snapshot into an aligned buffer (capped at 16 MiB).
pub fn decode_dag(blob: &[u8]) -> Result<ValueDag, StoreError> {
    let decoder = zstd::stream::read::Decoder::new(blob)
        .map_err(|e| StoreError::Codec(format!("zstd decoder init: {e}")))?;
    let mut raw = Vec::new();
    decoder
        .take(MAX_DECODED_DAG_BYTES + 1)
        .read_to_end(&mut raw)
        .map_err(|e| StoreError::Codec(format!("zstd decompress: {e}")))?;
    if (raw.len() as u64) > MAX_DECODED_DAG_BYTES {
        return Err(StoreError::Codec(format!(
            "decoded DAG exceeds limit {MAX_DECODED_DAG_BYTES} bytes"
        )));
    }
    let mut aligned: AlignedVec<16> = AlignedVec::with_capacity(raw.len());
    aligned.extend_from_slice(&raw);
    let dag = rkyv::from_bytes::<ValueDag, rkyv::rancor::Error>(&aligned)
        .map_err(|e| StoreError::Codec(format!("rkyv deserialize: {e}")))?;
    Ok(dag)
}
