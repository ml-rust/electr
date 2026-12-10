//! Pure-Rust electrical engineering library built on `numr`.

pub use electr_core as core;
pub use electr_fault as fault;
pub use electr_flow as flow;
pub use electr_protect as protect;
pub use electr_protect::{
    PanelCircuitLoad, PanelPhase, PhaseBalance, SldDiagramSpec, SldEdge, SldNode, SldNodeKind,
    SldOptions, balance_panel_phases, export_sld_svg, generate_sld_svg, generate_sld_svg_with_flow,
    summarize_panel_phases,
};
