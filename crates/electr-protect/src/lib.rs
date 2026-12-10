//! Cable sizing and voltage-drop checks, IEC 60255 inverse-time overcurrent relay curves and
//! grading coordination, panel phase balancing, and deterministic Single-Line Diagram (SLD) layout
//! and SVG export.

pub mod cable;
pub mod error;
pub mod panel;
pub mod relay;
pub mod sld;

pub use cable::{
    CableCatalog, CableSizingInput, CableSizingResult, CableSpec, ConductorMaterial,
    InstallationMethod, InsulationKind, evaluate_cable, size_cable, thermal_k_factor,
};
pub use error::ProtectError;
pub use panel::{
    PanelCircuitLoad, PanelPhase, PhaseBalance, balance_panel_phases, summarize_panel_phases,
};
pub use relay::{
    CoordinationPair, CoordinationPoint, CoordinationReport, RelayCurve, RelayPack, RelaySetting,
    check_coordination, solve_upstream_tms, trip_time_s,
};
pub use sld::{
    SldDiagramSpec, SldEdge, SldNode, SldNodeKind, SldOptions, export_sld_svg, generate_sld_svg,
    generate_sld_svg_with_flow,
};
