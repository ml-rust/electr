//! Typed error conditions and scalar validation helpers for `electr-protect`.

use thiserror::Error;

/// Errors produced during cable sizing, protection coordination, and SLD generation.
#[derive(Debug, Error)]
pub enum ProtectError {
    /// Error propagated from core network modeling or validation.
    #[error("network error: {0}")]
    Core(#[from] electr_core::ElectrError),

    /// Input parameter is non-finite, out of physical range, or incomplete.
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// No cable specification in the catalog meets ampacity, voltage-drop, and thermal limits.
    #[error("no suitable cable found: {0}")]
    NoSuitableCable(String),

    /// Relay pair cannot satisfy the required coordination time interval.
    #[error("protection coordination violation: {0}")]
    CoordinationViolation(String),

    /// JSON configuration pack serialization or deserialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub(crate) fn check_positive(value: f64, name: &str) -> Result<(), ProtectError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ProtectError::InvalidInput(format!(
            "{name} must be finite and positive, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, name: &str) -> Result<(), ProtectError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ProtectError::InvalidInput(format!(
            "{name} must be finite and non-negative, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_unit_upper(value: f64, name: &str) -> Result<(), ProtectError> {
    if !value.is_finite() || value <= 0.0 || value > 1.0 {
        return Err(ProtectError::InvalidInput(format!(
            "{name} must be in (0, 1], got {value}"
        )));
    }
    Ok(())
}
