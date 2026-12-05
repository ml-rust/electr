//! IEC 60909 symmetrical and asymmetrical short-circuit analysis (three-phase, single-line-to-ground,
//! line-to-line, and double-line-to-ground) via positive, negative, and zero sequence Z-bus on
//! `numr::Runtime`.

pub mod error;
pub mod iec60909;
pub mod zbus;

pub use error::FaultError;
pub use iec60909::{
    FaultKind, FaultOptions, FaultResult, VoltageFactorMode, calculate_all_buses_3ph,
    calculate_fault, calculate_fault_from_zbus, iec60909_dc_thermal_factor, iec60909_kappa,
    iec60909_thermal_current_ka, iec60909_voltage_factor,
};
pub use zbus::{SequenceZBus, build_sequence_zbus};
