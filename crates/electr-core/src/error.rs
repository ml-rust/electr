//! Error types and scalar validation helpers for `electr-core`.

use thiserror::Error;

use crate::ids::{BranchId, BusId};

/// Errors produced when building, validating, or serializing power networks and cable tables.
#[derive(Debug, Error)]
pub enum ElectrError {
    /// A parameter is out of range, non-finite, or physically invalid.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// Referenced bus identifier does not exist in the network.
    #[error("bus {0} not found")]
    BusNotFound(BusId),

    /// Referenced branch identifier does not exist in the network.
    #[error("branch {0} not found")]
    BranchNotFound(BranchId),

    /// An identifier already exists in the network or cable catalog.
    #[error("duplicate identifier: {0}")]
    DuplicateId(String),

    /// Network does not define a slack (swing) bus.
    #[error("network has no slack bus")]
    NoSlackBus,

    /// Network defines more than one slack (swing) bus.
    #[error("network has multiple slack buses")]
    MultipleSlackBuses,

    /// Network contains one or more buses unreachable from the slack bus.
    #[error("network is disconnected: {0}")]
    DisconnectedNetwork(String),

    /// JSON serialization or deserialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub(crate) fn check_finite(value: f64, name: &str) -> Result<(), ElectrError> {
    if !value.is_finite() {
        return Err(ElectrError::InvalidParameter(format!(
            "{name} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, name: &str) -> Result<(), ElectrError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ElectrError::InvalidParameter(format!(
            "{name} must be finite and positive, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, name: &str) -> Result<(), ElectrError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ElectrError::InvalidParameter(format!(
            "{name} must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}
