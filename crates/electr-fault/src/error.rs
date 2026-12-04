//! Typed error conditions for sequence Z-bus assembly and IEC 60909 short-circuit analysis.

use numr::dtype::DType;
use thiserror::Error;

/// Errors produced during sequence Z-bus construction or short-circuit fault analysis.
#[derive(Debug, Error)]
pub enum FaultError {
    /// Error propagated from core network modeling or validation.
    #[error("network error: {0}")]
    Core(#[from] electr_core::ElectrError),

    /// Error propagated from sequence Y-bus assembly.
    #[error("flow error: {0}")]
    Flow(#[from] electr_flow::FlowError),

    /// Requested `numr` element type is unsupported by this solver or runtime backend.
    #[error("unsupported floating-point dtype {0:?} for short-circuit analysis")]
    UnsupportedDType(DType),

    /// Error propagated from `numr` tensor allocation, linear solve, or device transfer.
    #[error("numr backend error: {0}")]
    Numr(#[from] numr::error::Error),

    /// Sequence admittance or Thevenin impedance is singular and cannot be inverted.
    #[error("singular sequence impedance: {0}")]
    SingularImpedance(String),

    /// Fault analysis options or bus selection failed input validation.
    #[error("invalid fault input: {0}")]
    InvalidFaultInput(String),
}

pub(crate) fn map_solve_error(err: numr::error::Error, sequence_label: &str) -> FaultError {
    match &err {
        numr::error::Error::Internal(msg) if msg.to_ascii_lowercase().contains("singular") => {
            FaultError::SingularImpedance(format!(
                "{sequence_label}-sequence admittance matrix is singular"
            ))
        }
        _ => FaultError::Numr(err),
    }
}
