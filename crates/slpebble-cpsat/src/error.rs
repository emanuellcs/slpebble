//! Errors returned by exact hypergraph recombination, solver backends, and exact synthesizers.

use slpebble_core::VerifyError;
use slpebble_pebble::PebbleError;
use thiserror::Error;

/// Error type for exact optimization and hypergraph recombination.
#[derive(Debug, Error)]
pub enum CpsatError {
    #[error("DAG verification failed: {0}")]
    Verify(#[from] VerifyError),
    #[error("pebbling error: {0}")]
    Pebble(#[from] PebbleError),
    #[error("exact backend unavailable: {0}")]
    BackendUnavailable(String),
    #[error("backend solver failed: {0}")]
    BackendFailed(String),
    #[error("JSON serialization failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
