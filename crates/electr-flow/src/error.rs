//! Typed error conditions for admittance assembly and AC power flow solvers.

use numr::dtype::DType;
use thiserror::Error;

/// Errors produced during bus admittance matrix assembly or AC power flow solving.
#[derive(Debug, Error)]
pub enum FlowError {
    /// Error propagated from core network modeling or validation.
    #[error("network error: {0}")]
    Core(#[from] electr_core::ElectrError),

    /// Requested `numr` element type is unsupported by this solver or runtime backend.
    #[error("unsupported floating-point dtype {0:?} for power flow")]
    UnsupportedDType(DType),

    /// Error propagated from `numr` tensor allocation, linear solve, or device transfer.
    #[error("numr backend error: {0}")]
    Numr(#[from] numr::error::Error),

    /// Iterative power flow solver failed to satisfy the mismatch tolerance within `max_iterations`.
    #[error(
        "power flow did not converge after {iterations} iterations \
         (max mismatch {max_mismatch_pu:.3e} pu)"
    )]
    DidNotConverge {
        /// Total Newton-Raphson iterations executed.
        iterations: usize,
        /// Largest absolute active/reactive power mismatch in per-unit on exit.
        max_mismatch_pu: f64,
    },

    /// Power-flow Jacobian matrix is singular or produced a non-finite update.
    #[error("power flow Jacobian matrix is singular")]
    SingularJacobian,
}

pub(crate) fn map_solve_error(err: numr::error::Error) -> FlowError {
    match &err {
        numr::error::Error::Internal(msg) if msg.to_ascii_lowercase().contains("singular") => {
            FlowError::SingularJacobian
        }
        _ => FlowError::Numr(err),
    }
}
