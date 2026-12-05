//! Deterministic hierarchical Single-Line Diagram (SLD) topological layout and IEC 60617 SVG export.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use electr_core::{
    Branch, BranchId, BranchKind, Bus, BusId, BusKind, Generator, Load, PowerNetwork,
};
use electr_flow::PowerFlowResult;
use serde::{Deserialize, Serialize};

use crate::error::{ProtectError, check_positive};

/// Canvas and labeling configuration for SVG Single-Line Diagram export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SldOptions {
    /// Output SVG canvas width in pixels (`> 0`).
    pub width_px: f64,
    /// Output SVG canvas height in pixels (`> 0`).
    pub height_px: f64,
    /// Diagram title rendered in the header and title block.
    pub title: String,
}

impl Default for SldOptions {
    fn default() -> Self {
        Self {
            width_px: 1200.0,
            height_px: 800.0,
            title: "Single-Line Diagram".to_owned(),
        }
    }
}

/// Classification of a graphical element in a Single-Line Diagram.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SldNodeKind {
    /// External utility grid / slack incomer source.
    SourceGrid,
    /// Two-winding power or distribution transformer.
    Transformer,
    /// Electrical busbar or switchboard section.
    Busbar,
    /// Circuit breaker / switchgear box on a feeder or incomer.
    Breaker,
    /// Cable or overhead line feeder segment.
    CableFeeder,
    /// Electrical load consumer.
    Load,
    /// Local synchronous or inverter-interfaced generator.
    Generator,
}

/// Positioned graphical node inside an [`SldDiagramSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SldNode {
    /// Deterministic unique element identifier within the diagram.
    pub id: String,
    /// IEC 60617 symbol classification.
    pub kind: SldNodeKind,
    /// Primary engineering label.
    pub label: String,
    /// Secondary rating or operating-state annotation (kV, kVA, A, p.u.).
    pub sublabel: String,
    /// Topological depth layer from source (`0`) downward.
    pub layer: usize,
    /// Center X coordinate in SVG canvas pixels.
    pub x: f64,
    /// Center Y coordinate in SVG canvas pixels.
    pub y: f64,
    /// Element bounding width in pixels (busbar length for [`SldNodeKind::Busbar`]).
    pub width: f64,
    /// Element bounding height in pixels.
    pub height: f64,
    /// Associated network bus identifier, if applicable.
    pub bus_id: Option<BusId>,
    /// Associated network branch identifier, if applicable.
    pub branch_id: Option<BranchId>,
    /// Whether the element is energized and closed.
    pub in_service: bool,
}

/// Orthogonal feeder or connection polyline between two diagram elements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SldEdge {
    /// Source node identifier.
    pub from_id: String,
    /// Destination node identifier.
    pub to_id: String,
    /// Ordered orthogonal polyline vertices `(x, y)` in SVG canvas pixels.
    pub points: Vec<(f64, f64)>,
    /// Optional feeder annotation.
    pub label: String,
    /// Whether the circuit is closed and energized.
    pub in_service: bool,
}

/// Complete layered topological specification of a Single-Line Diagram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SldDiagramSpec {
    /// Diagram title displayed in the header and title block.
    pub title: String,
    /// Underlying power network name.
    pub network_name: String,
    /// Network three-phase apparent power base in MVA.
    pub base_mva: f64,
    /// Nominal system frequency in Hz.
    pub freq_hz: f64,
    /// Total SVG canvas width in pixels.
    pub width_px: f64,
    /// Total SVG canvas height in pixels.
    pub height_px: f64,
    /// Deterministic list of positioned SLD elements.
    pub nodes: Vec<SldNode>,
    /// Deterministic list of orthogonal non-crossing conductor routes.
    pub edges: Vec<SldEdge>,
}

#[derive(Debug, Clone, Copy)]
struct BusLayout {
    layer_depth: usize,
    x: f64,
    y: f64,
    half_w: f64,
}

impl SldDiagramSpec {
    /// Builds a layered top-down SLD specification automatically from `network`.
    ///
    /// Computes BFS topological depth from the slack bus downward (Utility Grid -> HV Bus ->
    /// Breakers / Transformers -> LV Switchboards -> Cable Feeders -> Final Loads), busbar widths,
    /// and orthogonal non-crossing feeder coordinates.
    pub fn from_network(network: &PowerNetwork, opts: &SldOptions) -> Result<Self, ProtectError> {
        build_diagram_spec(network, None, opts)
    }

    /// Builds a layered top-down SLD specification annotated with converged AC power flow results.
    pub fn from_network_with_flow(
        network: &PowerNetwork,
        flow: &PowerFlowResult,
        opts: &SldOptions,
    ) -> Result<Self, ProtectError> {
        build_diagram_spec(network, Some(flow), opts)
    }

    /// Renders this diagram specification to a self-contained IEC 60617 vector SVG string.
    #[must_use]
    pub fn to_svg(&self) -> String {
        render_spec_to_svg(self)
    }
}

/// Generates a crisp IEC 60617 vector SVG Single-Line Diagram from `network` with the given `title`.
///
/// Automatically sizes the canvas to fit all topological layers cleanly without crowding.
pub fn export_sld_svg(network: &PowerNetwork, title: &str) -> Result<String, ProtectError> {
    network.validate()?;
    let (depth_count, max_layer_width) = measure_topology_extents(network)?;
    let width_px = (max_layer_width as f64 * 260.0).clamp(1200.0, 2400.0);
    let height_px = (depth_count as f64 * 210.0 + 220.0).clamp(800.0, 2000.0);
    let opts = SldOptions {
        width_px,
        height_px,
        title: title.to_owned(),
    };
    let spec = SldDiagramSpec::from_network(network, &opts)?;
    Ok(spec.to_svg())
}

/// Generates a deterministic, self-contained SVG Single-Line Diagram from `network`.
///
/// Computes hierarchical vertical layers via BFS starting from the Slack bus and renders
/// busbars, utility/generator sources, circuit breakers, line feeders, double-circle transformer
/// symbols, load arrows, and engineering rating labels.
pub fn generate_sld_svg(network: &PowerNetwork, opts: &SldOptions) -> Result<String, ProtectError> {
    let spec = SldDiagramSpec::from_network(network, opts)?;
    Ok(spec.to_svg())
}

/// Generates an SVG Single-Line Diagram annotated with solved bus voltages and branch loadings
/// from `flow`.
pub fn generate_sld_svg_with_flow(
    network: &PowerNetwork,
    flow: &PowerFlowResult,
    opts: &SldOptions,
) -> Result<String, ProtectError> {
    let spec = SldDiagramSpec::from_network_with_flow(network, flow, opts)?;
    Ok(spec.to_svg())
}

fn measure_topology_extents(network: &PowerNetwork) -> Result<(usize, usize), ProtectError> {
    let bfs = bfs_bus_layers(network)?;
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for &depth in bfs.layer_of.values() {
        *counts.entry(depth).or_insert(0) += 1;
    }
    let depth_count = counts.len().max(1);
    let max_width = counts.values().copied().max().unwrap_or(1);
    Ok((depth_count, max_width))
}

fn build_diagram_spec(
    network: &PowerNetwork,
    flow: Option<&PowerFlowResult>,
    opts: &SldOptions,
) -> Result<SldDiagramSpec, ProtectError> {
    check_positive(opts.width_px, "width_px")?;
    check_positive(opts.height_px, "height_px")?;
    network.validate()?;

    let bus_layouts = compute_hierarchical_layout(network, opts.width_px, opts.height_px)?;

    let mut flow_buses = BTreeMap::new();
    let mut flow_branches = BTreeMap::new();
    if let Some(pf) = flow {
        for br in &pf.buses {
            flow_buses.insert(br.bus_id, br);
        }
        for bf in &pf.branches {
            flow_branches.insert(bf.branch_id, bf);
        }
    }

    let mut nodes: Vec<SldNode> = Vec::new();
    let mut edges: Vec<SldEdge> = Vec::new();

    // 1. Sources (Utility Grid on slack bus when no explicit generator, plus all generators)
    let mut gens_by_bus: BTreeMap<BusId, Vec<&Generator>> = BTreeMap::new();
    for generator in network.generators.values() {
        gens_by_bus
            .entry(generator.bus)
            .or_default()
            .push(generator);
    }

    for (bus_id, bus) in &network.buses {
        let lay = bus_layout(&bus_layouts, *bus_id)?;
        let source_layer = 2 * lay.layer_depth;
        if let Some(bus_gens) = gens_by_bus.get(bus_id) {
            let n = bus_gens.len();
            for (idx, generator) in bus_gens.iter().enumerate() {
                let gx = lay.x + (idx as f64 - 0.5 * (n as f64 - 1.0)) * 42.0;
                let gy = lay.y - 44.0;
                let node_id = format!("gen-{}", generator.id.0);
                nodes.push(SldNode {
                    id: node_id.clone(),
                    kind: SldNodeKind::Generator,
                    label: format!("G{} ({:.1} MVA)", generator.id.0, generator.s_rated_mva),
                    sublabel: format!("{:.2} kV | P={:.2} MW", bus.base_kv, generator.p_mw),
                    layer: source_layer,
                    x: gx,
                    y: gy,
                    width: 26.0,
                    height: 26.0,
                    bus_id: Some(*bus_id),
                    branch_id: None,
                    in_service: true,
                });
                edges.push(SldEdge {
                    from_id: node_id,
                    to_id: format!("bus-{}", bus_id.0),
                    points: vec![(gx, gy + 13.0), (gx, lay.y)],
                    label: String::new(),
                    in_service: true,
                });
            }
        } else if bus.kind == BusKind::Slack {
            let gy = lay.y - 44.0;
            let node_id = format!("grid-{}", bus_id.0);
            nodes.push(SldNode {
                id: node_id.clone(),
                kind: SldNodeKind::SourceGrid,
                label: "GRID".to_owned(),
                sublabel: format!("{:.2} kV Utility", bus.base_kv),
                layer: source_layer,
                x: lay.x,
                y: gy,
                width: 28.0,
                height: 28.0,
                bus_id: Some(*bus_id),
                branch_id: None,
                in_service: true,
            });
            edges.push(SldEdge {
                from_id: node_id,
                to_id: format!("bus-{}", bus_id.0),
                points: vec![(lay.x, gy + 14.0), (lay.x, lay.y)],
                label: String::new(),
                in_service: true,
            });
        }
    }

    // 2. Busbars
    for (bus_id, bus) in &network.buses {
        let lay = bus_layout(&bus_layouts, *bus_id)?;
        let kind_tag = match bus.kind {
            BusKind::Slack => "Slack",
            BusKind::Pv => "PV",
            BusKind::Pq => "PQ",
        };
        let sublabel = if let Some(pf_bus) = flow_buses.get(bus_id) {
            format!(
                "{:.2} kV ({kind_tag}) | {:.3} pu",
                bus.base_kv, pf_bus.v_mag_pu
            )
        } else {
            format!("{:.2} kV ({kind_tag})", bus.base_kv)
        };
        nodes.push(SldNode {
            id: format!("bus-{}", bus_id.0),
            kind: SldNodeKind::Busbar,
            label: bus.name.clone(),
            sublabel,
            layer: 2 * lay.layer_depth + 1,
            x: lay.x,
            y: lay.y,
            width: 2.0 * lay.half_w,
            height: 6.0,
            bus_id: Some(*bus_id),
            branch_id: None,
            in_service: true,
        });
    }

    // 3. Branches (orthogonal feeders, circuit breakers, and transformers)
    let mut pair_groups: BTreeMap<(BusId, BusId), Vec<&Branch>> = BTreeMap::new();
    for branch in network.branches.values() {
        let key = if branch.from <= branch.to {
            (branch.from, branch.to)
        } else {
            (branch.to, branch.from)
        };
        pair_groups.entry(key).or_default().push(branch);
    }

    // Track horizontal bend lanes per layer-transition pair so sibling orthogonal feeders never overlap.
    let mut transition_lane_counter: BTreeMap<(usize, usize), usize> = BTreeMap::new();

    for group in pair_groups.values() {
        let count = group.len();
        for (idx, branch) in group.iter().enumerate() {
            let from_lay = bus_layout(&bus_layouts, branch.from)?;
            let to_lay = bus_layout(&bus_layouts, branch.to)?;
            let from_bus = network.bus(branch.from)?;
            let to_bus = network.bus(branch.to)?;
            let parallel_offset = (idx as f64 - 0.5 * (count as f64 - 1.0)) * 28.0;
            let flow_loading = flow_branches.get(&branch.id).map(|bf| bf.loading_pct);

            let same_layer = (from_lay.y - to_lay.y).abs() < 1.0;
            if same_layer {
                append_same_layer_branch(
                    branch,
                    from_bus,
                    to_bus,
                    from_lay,
                    to_lay,
                    parallel_offset,
                    flow_loading,
                    &mut nodes,
                    &mut edges,
                );
            } else {
                let (top_bus, bot_bus, top_lay, bot_lay) = if from_lay.y <= to_lay.y {
                    (from_bus, to_bus, from_lay, to_lay)
                } else {
                    (to_bus, from_bus, to_lay, from_lay)
                };
                let lane_key = (top_lay.layer_depth, bot_lay.layer_depth);
                let counter = transition_lane_counter.entry(lane_key).or_insert(0);
                let lane_idx = *counter;
                *counter += 1;
                append_vertical_orthogonal_branch(
                    branch,
                    top_bus,
                    bot_bus,
                    top_lay,
                    bot_lay,
                    parallel_offset,
                    lane_idx,
                    flow_loading,
                    &mut nodes,
                    &mut edges,
                );
            }
        }
    }

    // 4. Loads
    let mut loads_by_bus: BTreeMap<BusId, Vec<&Load>> = BTreeMap::new();
    for load in network.loads.values() {
        loads_by_bus.entry(load.bus).or_default().push(load);
    }

    for (bus_id, bus_loads) in &loads_by_bus {
        let lay = bus_layout(&bus_layouts, *bus_id)?;
        let n = bus_loads.len();
        for (idx, load) in bus_loads.iter().enumerate() {
            let lx = lay.x + (idx as f64 - 0.5 * (n as f64 - 1.0)) * 38.0;
            let ly = lay.y + 34.0;
            let node_id = format!("load-{}", load.id.0);
            nodes.push(SldNode {
                id: node_id.clone(),
                kind: SldNodeKind::Load,
                label: format!("LD{} {:.2} MW", load.id.0, load.p_mw),
                sublabel: format!("{:.2} Mvar", load.q_mvar),
                layer: 2 * lay.layer_depth + 2,
                x: lx,
                y: ly,
                width: 14.0,
                height: 24.0,
                bus_id: Some(*bus_id),
                branch_id: None,
                in_service: true,
            });
            edges.push(SldEdge {
                from_id: format!("bus-{}", bus_id.0),
                to_id: node_id,
                points: vec![(lx, lay.y), (lx, ly - 10.0)],
                label: String::new(),
                in_service: true,
            });
        }
    }

    let header_title = if opts.title.trim().is_empty() {
        network.name.clone()
    } else {
        opts.title.clone()
    };

    Ok(SldDiagramSpec {
        title: header_title,
        network_name: network.name.clone(),
        base_mva: network.base_mva,
        freq_hz: network.freq_hz,
        width_px: opts.width_px,
        height_px: opts.height_px,
        nodes,
        edges,
    })
}

#[allow(clippy::too_many_arguments)]
fn append_same_layer_branch(
    branch: &Branch,
    from_bus: &Bus,
    to_bus: &Bus,
    from_lay: BusLayout,
    to_lay: BusLayout,
    parallel_offset: f64,
    flow_loading: Option<f64>,
    nodes: &mut Vec<SldNode>,
    edges: &mut Vec<SldEdge>,
) {
    let sx = (from_lay.x + parallel_offset * 0.4).clamp(
        from_lay.x - from_lay.half_w * 0.85,
        from_lay.x + from_lay.half_w * 0.85,
    );
    let ex = (to_lay.x + parallel_offset * 0.4).clamp(
        to_lay.x - to_lay.half_w * 0.85,
        to_lay.x + to_lay.half_w * 0.85,
    );
    let arch_y = from_lay.y - 32.0 - parallel_offset.abs();
    let mx = 0.5 * (sx + ex);
    let layer = 2 * from_lay.layer_depth + 1;

    let (kind, label, sublabel, sym_w, sym_h) =
        describe_branch_node(branch, from_bus, to_bus, flow_loading);
    let elem_id = format!("branch-{}", branch.id.0);

    // Circuit breaker at sending end of tie branch
    let cb_id = format!("cb-{}-a", branch.id.0);
    nodes.push(SldNode {
        id: cb_id,
        kind: SldNodeKind::Breaker,
        label: format!("CB{}", branch.id.0),
        sublabel: String::new(),
        layer,
        x: sx,
        y: from_lay.y - 14.0,
        width: 10.0,
        height: 10.0,
        bus_id: Some(from_bus.id),
        branch_id: Some(branch.id),
        in_service: branch.in_service,
    });

    nodes.push(SldNode {
        id: elem_id,
        kind,
        label: label.clone(),
        sublabel,
        layer,
        x: mx,
        y: arch_y,
        width: sym_w,
        height: sym_h,
        bus_id: None,
        branch_id: Some(branch.id),
        in_service: branch.in_service,
    });

    edges.push(SldEdge {
        from_id: format!("bus-{}", from_bus.id.0),
        to_id: format!("bus-{}", to_bus.id.0),
        points: vec![(sx, from_lay.y), (sx, arch_y), (ex, arch_y), (ex, to_lay.y)],
        label,
        in_service: branch.in_service,
    });
}

#[allow(clippy::too_many_arguments)]
fn append_vertical_orthogonal_branch(
    branch: &Branch,
    top_bus: &Bus,
    bot_bus: &Bus,
    top_lay: BusLayout,
    bot_lay: BusLayout,
    parallel_offset: f64,
    lane_idx: usize,
    flow_loading: Option<f64>,
    nodes: &mut Vec<SldNode>,
    edges: &mut Vec<SldEdge>,
) {
    // Anchor on the top bus toward the child bus's X to avoid crossings between sibling feeders.
    let target_top_x = top_lay.x
        + (bot_lay.x - top_lay.x).clamp(-top_lay.half_w * 0.72, top_lay.half_w * 0.72)
        + parallel_offset;
    let sx = target_top_x.clamp(
        top_lay.x - top_lay.half_w * 0.85,
        top_lay.x + top_lay.half_w * 0.85,
    );
    let ex = (bot_lay.x + parallel_offset).clamp(
        bot_lay.x - bot_lay.half_w * 0.85,
        bot_lay.x + bot_lay.half_w * 0.85,
    );

    let dy = (bot_lay.y - top_lay.y).max(1.0);
    let layer = 2 * top_lay.layer_depth + 2;

    let (kind, label, sublabel, sym_w, sym_h) =
        describe_branch_node(branch, top_bus, bot_bus, flow_loading);
    let elem_id = format!("branch-{}", branch.id.0);

    let (points, sym_x, sym_y, cb_top_y, cb_bot_y) = if (sx - ex).abs() < 1.0 {
        let mid_y = top_lay.y + 0.5 * dy;
        let cb1_y = top_lay.y + (dy * 0.16).clamp(14.0, 24.0);
        let cb2_y = bot_lay.y - (dy * 0.16).clamp(14.0, 24.0);
        (
            vec![(sx, top_lay.y), (sx, bot_lay.y)],
            sx,
            mid_y,
            cb1_y,
            cb2_y,
        )
    } else {
        // Orthogonal 3-segment route with staggered horizontal bend lane.
        let corridor_start = top_lay.y + (dy * 0.24).clamp(24.0, 44.0);
        let corridor_span = (dy * 0.20).clamp(14.0, 36.0);
        let lane_frac = ((lane_idx % 5) as f64) / 4.0;
        let y_bend = corridor_start + lane_frac * corridor_span;
        let sym_y = y_bend + 0.52 * (bot_lay.y - y_bend);
        let cb1_y = top_lay.y + ((y_bend - top_lay.y) * 0.5).clamp(12.0, 20.0);
        let cb2_y = bot_lay.y - ((bot_lay.y - sym_y) * 0.45).clamp(12.0, 20.0);
        (
            vec![(sx, top_lay.y), (sx, y_bend), (ex, y_bend), (ex, bot_lay.y)],
            ex,
            sym_y,
            cb1_y,
            cb2_y,
        )
    };

    // Upper circuit breaker near top busbar
    nodes.push(SldNode {
        id: format!("cb-{}-top", branch.id.0),
        kind: SldNodeKind::Breaker,
        label: format!("CB{}A", branch.id.0),
        sublabel: String::new(),
        layer,
        x: sx,
        y: cb_top_y,
        width: 10.0,
        height: 10.0,
        bus_id: Some(top_bus.id),
        branch_id: Some(branch.id),
        in_service: branch.in_service,
    });

    // Lower circuit breaker near bottom busbar when vertical clearance permits
    if (bot_lay.y - sym_y) >= 28.0 {
        nodes.push(SldNode {
            id: format!("cb-{}-bot", branch.id.0),
            kind: SldNodeKind::Breaker,
            label: format!("CB{}B", branch.id.0),
            sublabel: String::new(),
            layer,
            x: ex,
            y: cb_bot_y,
            width: 10.0,
            height: 10.0,
            bus_id: Some(bot_bus.id),
            branch_id: Some(branch.id),
            in_service: branch.in_service,
        });
    }

    nodes.push(SldNode {
        id: elem_id,
        kind,
        label: label.clone(),
        sublabel,
        layer,
        x: sym_x,
        y: sym_y,
        width: sym_w,
        height: sym_h,
        bus_id: None,
        branch_id: Some(branch.id),
        in_service: branch.in_service,
    });

    edges.push(SldEdge {
        from_id: format!("bus-{}", top_bus.id.0),
        to_id: format!("bus-{}", bot_bus.id.0),
        points,
        label,
        in_service: branch.in_service,
    });
}

fn describe_branch_node(
    branch: &Branch,
    from_bus: &Bus,
    to_bus: &Bus,
    flow_loading_pct: Option<f64>,
) -> (SldNodeKind, String, String, f64, f64) {
    match &branch.kind {
        BranchKind::Line { rating_mva, .. } => {
            let label = format_branch_label("L", branch.id.0, *rating_mva, None, flow_loading_pct);
            let sublabel = if *rating_mva > 0.0 {
                let kva = rating_mva * 1000.0;
                let i_rated_a = kva / (3.0_f64.sqrt() * from_bus.base_kv);
                format!(
                    "{:.2} kV | {kva:.0} kVA | {i_rated_a:.0} A",
                    from_bus.base_kv
                )
            } else {
                format!("{:.2} kV", from_bus.base_kv)
            };
            (SldNodeKind::CableFeeder, label, sublabel, 12.0, 12.0)
        }
        BranchKind::Transformer {
            rating_mva,
            vector_group,
            ..
        } => {
            let label = format_branch_label(
                "T",
                branch.id.0,
                *rating_mva,
                Some(vector_group.as_str()),
                flow_loading_pct,
            );
            let sublabel = if *rating_mva > 0.0 {
                let kva = rating_mva * 1000.0;
                let v_sec = to_bus.base_kv.min(from_bus.base_kv);
                let i_sec_a = kva / (3.0_f64.sqrt() * v_sec);
                format!(
                    "{:.2}/{:.2} kV | {kva:.0} kVA | {i_sec_a:.0} A",
                    from_bus.base_kv, to_bus.base_kv
                )
            } else {
                format!("{:.2}/{:.2} kV", from_bus.base_kv, to_bus.base_kv)
            };
            (SldNodeKind::Transformer, label, sublabel, 22.0, 32.0)
        }
    }
}

fn render_spec_to_svg(spec: &SldDiagramSpec) -> String {
    let mut svg = String::with_capacity(12288);
    let w = spec.width_px;
    let h = spec.height_px;

    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.1} {h:.1}\" \
         width=\"{w:.1}\" height=\"{h:.1}\">"
    );
    svg.push_str(
        "  <style>\n\
         \x20   .bg { fill: #ffffff; }\n\
         \x20   .border { fill: none; stroke: #cbd5e1; stroke-width: 1.5; }\n\
         \x20   .title-box { fill: #f8fafc; stroke: #334155; stroke-width: 1.25; }\n\
         \x20   .title { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 16px; font-weight: 700; fill: #0f172a; }\n\
         \x20   .subtitle { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; fill: #475569; }\n\
         \x20   .bus { stroke: #0f172a; stroke-width: 5; stroke-linecap: round; }\n\
         \x20   .line { stroke: #1e293b; stroke-width: 2; fill: none; stroke-linejoin: miter; }\n\
         \x20   .line-open { stroke: #94a3b8; stroke-width: 1.75; stroke-dasharray: 6 4; fill: none; }\n\
         \x20   .xfmr { stroke: #0f766e; stroke-width: 2; fill: #ffffff; fill-opacity: 0.85; }\n\
         \x20   .breaker { stroke: #0f172a; stroke-width: 1.75; fill: #ffffff; }\n\
         \x20   .breaker-open { stroke: #94a3b8; stroke-width: 1.5; stroke-dasharray: 3 2; fill: #f8fafc; }\n\
         \x20   .breaker-mark { stroke: #0f172a; stroke-width: 1.25; fill: none; }\n\
         \x20   .gen { stroke: #1d4ed8; stroke-width: 2; fill: #eff6ff; }\n\
         \x20   .grid { stroke: #0f172a; stroke-width: 2; fill: #e2e8f0; }\n\
         \x20   .grid-wave { stroke: #0f172a; stroke-width: 1.6; fill: none; }\n\
         \x20   .feeder-dot { fill: #1e293b; stroke: none; }\n\
         \x20   .load-stem { stroke: #b91c1c; stroke-width: 2; fill: none; }\n\
         \x20   .load-arrow { fill: #b91c1c; stroke: none; }\n\
         \x20   .label { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; font-weight: 600; fill: #0f172a; }\n\
         \x20   .meta { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 10px; fill: #475569; }\n\
         \x20   .sym { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; font-weight: 700; fill: #1d4ed8; }\n\
         \x20 </style>\n",
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"0\" y=\"0\" width=\"{w:.1}\" height=\"{h:.1}\" class=\"bg\"/>"
    );
    let _ = writeln!(
        svg,
        "  <rect x=\"10.0\" y=\"10.0\" width=\"{:.1}\" height=\"{:.1}\" class=\"border\"/>",
        (w - 20.0).max(1.0),
        (h - 20.0).max(1.0)
    );

    // Top-left header
    let _ = writeln!(
        svg,
        "  <text x=\"24.0\" y=\"30.0\" class=\"title\">{}</text>",
        escape_xml(&spec.title)
    );
    let _ = writeln!(
        svg,
        "  <text x=\"24.0\" y=\"48.0\" class=\"subtitle\">{} | S_base = {:.1} MVA | f = {:.1} Hz</text>",
        escape_xml(&spec.network_name),
        spec.base_mva,
        spec.freq_hz
    );

    // 1. Edges (orthogonal conductors)
    svg.push_str("  <g id=\"edges\">\n");
    for edge in &spec.edges {
        if edge.points.len() < 2 {
            continue;
        }
        let class = if edge.in_service { "line" } else { "line-open" };
        let mut d = String::with_capacity(edge.points.len() * 18);
        for (idx, &(px, py)) in edge.points.iter().enumerate() {
            let cmd = if idx == 0 { 'M' } else { 'L' };
            let _ = write!(d, "{cmd} {px:.1} {py:.1} ");
        }
        let _ = writeln!(svg, "    <path d=\"{}\" class=\"{class}\"/>", d.trim_end());
    }
    svg.push_str("  </g>\n");

    // 2. Transformers & Cable Feeders
    svg.push_str("  <g id=\"branches\">\n");
    for node in &spec.nodes {
        match node.kind {
            SldNodeKind::Transformer => render_transformer_node(&mut svg, node),
            SldNodeKind::CableFeeder => render_cable_feeder_node(&mut svg, node),
            _ => {}
        }
    }
    svg.push_str("  </g>\n");

    // 3. Circuit Breakers
    svg.push_str("  <g id=\"breakers\">\n");
    for node in &spec.nodes {
        if node.kind == SldNodeKind::Breaker {
            render_breaker_node(&mut svg, node);
        }
    }
    svg.push_str("  </g>\n");

    // 4. Sources (Utility Grid & Generators)
    svg.push_str("  <g id=\"sources\">\n");
    for node in &spec.nodes {
        match node.kind {
            SldNodeKind::SourceGrid => render_source_grid_node(&mut svg, node),
            SldNodeKind::Generator => render_generator_node(&mut svg, node),
            _ => {}
        }
    }
    svg.push_str("  </g>\n");

    // 5. Loads
    svg.push_str("  <g id=\"loads\">\n");
    for node in &spec.nodes {
        if node.kind == SldNodeKind::Load {
            render_load_node(&mut svg, node);
        }
    }
    svg.push_str("  </g>\n");

    // 6. Busbars rendered last so heavy busbar strokes sit cleanly over junctions
    svg.push_str("  <g id=\"buses\">\n");
    for node in &spec.nodes {
        if node.kind == SldNodeKind::Busbar {
            render_busbar_node(&mut svg, node);
        }
    }
    svg.push_str("  </g>\n");

    // 7. Engineering Title Block (IEC 60617 corner block)
    render_title_block(&mut svg, spec);

    svg.push_str("</svg>\n");
    svg
}

fn render_busbar_node(svg: &mut String, node: &SldNode) {
    let half_w = 0.5 * node.width;
    let x1 = node.x - half_w;
    let x2 = node.x + half_w;
    let _ = writeln!(
        svg,
        "    <line x1=\"{x1:.1}\" y1=\"{:.1}\" x2=\"{x2:.1}\" y2=\"{:.1}\" class=\"bus\"/>",
        node.y, node.y
    );
    let lx = x2 + 8.0;
    let _ = writeln!(
        svg,
        "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"label\">{}</text>",
        node.y - 2.0,
        escape_xml(&node.label)
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
        node.y + 11.0,
        escape_xml(&node.sublabel)
    );
}

fn render_source_grid_node(svg: &mut String, node: &SldNode) {
    let r = 14.0;
    let cx = node.x;
    let cy = node.y;
    let _ = writeln!(
        svg,
        "    <circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" class=\"grid\"/>"
    );
    // IEC 60617 sinusoidal AC wave inside utility source circle
    let _ = writeln!(
        svg,
        "    <path d=\"M {:.1} {:.1} Q {:.1} {:.1} {:.1} {:.1} T {:.1} {:.1}\" class=\"grid-wave\"/>",
        cx - 7.5,
        cy,
        cx - 3.8,
        cy - 6.0,
        cx,
        cy,
        cx + 7.5,
        cy
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"label\">{}</text>",
        cx + r + 6.0,
        cy - 1.0,
        escape_xml(&node.label)
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
        cx + r + 6.0,
        cy + 11.0,
        escape_xml(&node.sublabel)
    );
}

fn render_generator_node(svg: &mut String, node: &SldNode) {
    let r = 13.0;
    let _ = writeln!(
        svg,
        "    <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{r:.1}\" class=\"gen\"/>",
        node.x, node.y
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" class=\"sym\">G</text>",
        node.x,
        node.y + 4.0
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
        node.x + r + 5.0,
        node.y + 3.0,
        escape_xml(&node.label)
    );
}

fn render_transformer_node(svg: &mut String, node: &SldNode) {
    let r = 10.0;
    let sep = 6.0;
    // IEC 60617 interlocking two-winding overlapping circles
    let _ = writeln!(
        svg,
        "    <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{r:.1}\" class=\"xfmr\"/>",
        node.x,
        node.y - sep
    );
    let _ = writeln!(
        svg,
        "    <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"{r:.1}\" class=\"xfmr\"/>",
        node.x,
        node.y + sep
    );
    let lx = node.x + r + 8.0;
    let _ = writeln!(
        svg,
        "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"label\">{}</text>",
        node.y - 1.0,
        escape_xml(&node.label)
    );
    if !node.sublabel.is_empty() {
        let _ = writeln!(
            svg,
            "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
            node.y + 11.0,
            escape_xml(&node.sublabel)
        );
    }
}

fn render_cable_feeder_node(svg: &mut String, node: &SldNode) {
    let _ = writeln!(
        svg,
        "    <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.0\" class=\"feeder-dot\"/>",
        node.x, node.y
    );
    let lx = node.x + 8.0;
    let _ = writeln!(
        svg,
        "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
        node.y - 2.0,
        escape_xml(&node.label)
    );
    if !node.sublabel.is_empty() {
        let _ = writeln!(
            svg,
            "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
            node.y + 10.0,
            escape_xml(&node.sublabel)
        );
    }
}

fn render_breaker_node(svg: &mut String, node: &SldNode) {
    let half = 5.0;
    let class = if node.in_service {
        "breaker"
    } else {
        "breaker-open"
    };
    let _ = writeln!(
        svg,
        "    <rect x=\"{:.1}\" y=\"{:.1}\" width=\"10.0\" height=\"10.0\" class=\"{class}\"/>",
        node.x - half,
        node.y - half
    );
    if node.in_service {
        let _ = writeln!(
            svg,
            "    <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" class=\"breaker-mark\"/>",
            node.x - 3.0,
            node.y - 3.0,
            node.x + 3.0,
            node.y + 3.0
        );
        let _ = writeln!(
            svg,
            "    <line x1=\"{:.1}\" y1=\"{:.1}\" x2=\"{:.1}\" y2=\"{:.1}\" class=\"breaker-mark\"/>",
            node.x + 3.0,
            node.y - 3.0,
            node.x - 3.0,
            node.y + 3.0
        );
    }
}

fn render_load_node(svg: &mut String, node: &SldNode) {
    let tip_y = node.y;
    let base_y = node.y - 10.0;
    let _ = writeln!(
        svg,
        "    <polygon points=\"{:.1},{base_y:.1} {:.1},{base_y:.1} {:.1},{tip_y:.1}\" class=\"load-arrow\"/>",
        node.x - 5.0,
        node.x + 5.0,
        node.x
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" class=\"meta\">{}</text>",
        node.x,
        tip_y + 12.0,
        escape_xml(&node.label)
    );
}

fn render_title_block(svg: &mut String, spec: &SldDiagramSpec) {
    let box_w = 270.0_f64.min((spec.width_px - 32.0).max(120.0));
    let box_h = 54.0_f64.min((spec.height_px - 32.0).max(40.0));
    let bx = spec.width_px - box_w - 16.0;
    let by = spec.height_px - box_h - 16.0;
    let bus_count = spec
        .nodes
        .iter()
        .filter(|n| n.kind == SldNodeKind::Busbar)
        .count();
    let xfmr_count = spec
        .nodes
        .iter()
        .filter(|n| n.kind == SldNodeKind::Transformer)
        .count();
    let cb_count = spec
        .nodes
        .iter()
        .filter(|n| n.kind == SldNodeKind::Breaker)
        .count();

    svg.push_str("  <g id=\"title-block\">\n");
    let _ = writeln!(
        svg,
        "    <rect x=\"{bx:.1}\" y=\"{by:.1}\" width=\"{box_w:.1}\" height=\"{box_h:.1}\" class=\"title-box\"/>"
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"label\">{}</text>",
        bx + 8.0,
        by + 16.0,
        escape_xml(&spec.title)
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"meta\">IEC 60617 SLD | S_base={:.1} MVA | {:.0} Hz</text>",
        bx + 8.0,
        by + 31.0,
        spec.base_mva,
        spec.freq_hz
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"meta\">Buses: {bus_count} | Xfmrs: {xfmr_count} | Breakers: {cb_count}</text>",
        bx + 8.0,
        by + 45.0
    );
    svg.push_str("  </g>\n");
}

fn bus_layout(
    bus_layouts: &BTreeMap<BusId, BusLayout>,
    bus_id: BusId,
) -> Result<BusLayout, ProtectError> {
    bus_layouts.get(&bus_id).copied().ok_or(ProtectError::Core(
        electr_core::ElectrError::BusNotFound(bus_id),
    ))
}

struct BfsLayers {
    layer_of: BTreeMap<BusId, usize>,
    parent_of: BTreeMap<BusId, Option<BusId>>,
}

fn bfs_bus_layers(network: &PowerNetwork) -> Result<BfsLayers, ProtectError> {
    let slack_id = network
        .buses
        .values()
        .find(|b| b.kind == BusKind::Slack)
        .map(|b| b.id)
        .ok_or(ProtectError::Core(electr_core::ElectrError::NoSlackBus))?;

    let mut adj: BTreeMap<BusId, BTreeSet<BusId>> = BTreeMap::new();
    for branch in network.branches.values() {
        if branch.in_service {
            adj.entry(branch.from).or_default().insert(branch.to);
            adj.entry(branch.to).or_default().insert(branch.from);
        }
    }

    let mut layer_of: BTreeMap<BusId, usize> = BTreeMap::new();
    let mut parent_of: BTreeMap<BusId, Option<BusId>> = BTreeMap::new();
    let mut queue = VecDeque::new();

    layer_of.insert(slack_id, 0);
    parent_of.insert(slack_id, None);
    queue.push_back(slack_id);

    while let Some(curr) = queue.pop_front() {
        let curr_layer = layer_of.get(&curr).copied().unwrap_or(0);
        if let Some(neighbors) = adj.get(&curr) {
            for &next in neighbors {
                if let Entry::Vacant(entry) = layer_of.entry(next) {
                    entry.insert(curr_layer + 1);
                    parent_of.insert(next, Some(curr));
                    queue.push_back(next);
                }
            }
        }
    }

    Ok(BfsLayers {
        layer_of,
        parent_of,
    })
}

fn compute_hierarchical_layout(
    network: &PowerNetwork,
    width_px: f64,
    height_px: f64,
) -> Result<BTreeMap<BusId, BusLayout>, ProtectError> {
    let BfsLayers {
        layer_of,
        parent_of,
    } = bfs_bus_layers(network)?;

    let mut layers: BTreeMap<usize, Vec<BusId>> = BTreeMap::new();
    for (&bus_id, &layer) in &layer_of {
        layers.entry(layer).or_default().push(bus_id);
    }

    let max_layer = layers.keys().copied().max().unwrap_or(0);
    let pad_x = 110.0_f64.min(width_px * 0.14);
    let span_w = (width_px - 2.0 * pad_x).max(width_px * 0.5);
    let left_x = 0.5 * (width_px - span_w);

    let y_start = (height_px * 0.17).max(84.0).min(height_px * 0.35);
    let y_end = (height_px - 110.0)
        .max(y_start + 32.0)
        .min(height_px * 0.84);

    let mut prev_rank: BTreeMap<BusId, usize> = BTreeMap::new();
    let mut result = BTreeMap::new();

    for layer_idx in 0..=max_layer {
        let Some(buses_in_layer) = layers.get_mut(&layer_idx) else {
            continue;
        };
        if layer_idx > 0 {
            buses_in_layer.sort_by(|a, b| {
                let pa = parent_of
                    .get(a)
                    .and_then(|p| *p)
                    .and_then(|pid| prev_rank.get(&pid).copied())
                    .unwrap_or(usize::MAX);
                let pb = parent_of
                    .get(b)
                    .and_then(|p| *p)
                    .and_then(|pid| prev_rank.get(&pid).copied())
                    .unwrap_or(usize::MAX);
                pa.cmp(&pb).then_with(|| a.cmp(b))
            });
        } else {
            buses_in_layer.sort();
        }

        let count = buses_in_layer.len();
        let y = if max_layer == 0 {
            0.5 * (y_start + y_end)
        } else {
            y_start + (layer_idx as f64 / max_layer as f64) * (y_end - y_start)
        };
        let slot_w = span_w / (count.max(1) as f64);
        let half_w = (slot_w * 0.28).clamp(28.0, 74.0);

        for (pos, &bus_id) in buses_in_layer.iter().enumerate() {
            prev_rank.insert(bus_id, pos);
            let x = if count == 1 {
                0.5 * width_px
            } else {
                left_x + ((pos as f64 + 0.5) / (count as f64)) * span_w
            };
            result.insert(
                bus_id,
                BusLayout {
                    layer_depth: layer_idx,
                    x,
                    y,
                    half_w,
                },
            );
        }
    }

    Ok(result)
}

fn format_branch_label(
    prefix: &str,
    id: u32,
    rating_mva: f64,
    vector_group: Option<&str>,
    flow_loading_pct: Option<f64>,
) -> String {
    let mut label = String::with_capacity(24);
    let _ = write!(label, "{prefix}{id}");
    if let Some(vg) = vector_group {
        let trimmed = vg.trim();
        if !trimmed.is_empty() {
            label.push(' ');
            label.push_str(trimmed);
        }
    }
    if rating_mva > 0.0 {
        let _ = write!(label, " {rating_mva:.1} MVA");
    }
    if let Some(loading) = flow_loading_pct {
        let _ = write!(label, " {loading:.0}%");
    }
    label
}

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use electr_core::{
        Branch, BranchId, BranchKind, Bus, BusId, BusKind, Generator, GeneratorId, Load, LoadId,
        PowerNetwork,
    };
    use electr_flow::{BranchFlowResult, BusResult, PowerFlowResult};

    use super::{
        SldDiagramSpec, SldNodeKind, SldOptions, export_sld_svg, generate_sld_svg,
        generate_sld_svg_with_flow,
    };
    use crate::error::ProtectError;

    fn sample_multi_bus_network() -> Result<PowerNetwork, ProtectError> {
        let mut net = PowerNetwork::new("Plant Substation <A&B>", 100.0, 50.0);
        net.add_bus(Bus::new(BusId(1), "Grid Incomer", BusKind::Slack, 33.0))?;
        net.add_bus(Bus::new(BusId(2), "MV Switchboard", BusKind::Pv, 11.0))?;
        net.add_bus(Bus::new(BusId(3), "LV Distribution A", BusKind::Pq, 0.4))?;
        net.add_bus(Bus::new(BusId(4), "LV Distribution B", BusKind::Pq, 0.4))?;

        net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Transformer {
                r_pu: 0.008,
                x_pu: 0.06,
                r0_pu: 0.008,
                x0_pu: 0.06,
                tap_ratio: 1.0,
                phase_shift_rad: 0.0,
                rating_mva: 20.0,
                vector_group: "Dyn11".to_owned(),
            },
            in_service: true,
        })?;
        net.add_branch(Branch {
            id: BranchId(2),
            from: BusId(2),
            to: BusId(3),
            kind: BranchKind::Transformer {
                r_pu: 0.012,
                x_pu: 0.05,
                r0_pu: 0.012,
                x0_pu: 0.05,
                tap_ratio: 1.0,
                phase_shift_rad: 0.0,
                rating_mva: 2.5,
                vector_group: "Dyn11".to_owned(),
            },
            in_service: true,
        })?;
        net.add_branch(Branch {
            id: BranchId(3),
            from: BusId(2),
            to: BusId(4),
            kind: BranchKind::Line {
                r_pu: 0.02,
                x_pu: 0.03,
                b_charging_pu: 0.001,
                r0_pu: 0.06,
                x0_pu: 0.09,
                rating_mva: 5.0,
            },
            in_service: true,
        })?;

        net.add_generator(Generator {
            id: GeneratorId(1),
            bus: BusId(2),
            p_mw: 1.5,
            q_mvar: 0.4,
            q_min_mvar: -0.5,
            q_max_mvar: 1.0,
            v_set_pu: 1.0,
            xd_subtransient_pu: 0.14,
            x2_pu: 0.14,
            x0_pu: 0.07,
            s_rated_mva: 3.0,
        })?;

        net.add_load(Load {
            id: LoadId(1),
            bus: BusId(3),
            p_mw: 1.2,
            q_mvar: 0.5,
            diversity_factor: 0.9,
        })?;
        net.add_load(Load {
            id: LoadId(2),
            bus: BusId(4),
            p_mw: 0.85,
            q_mvar: 0.3,
            diversity_factor: 0.85,
        })?;
        Ok(net)
    }

    fn verify_well_formed_xml_tags(xml: &str) -> Result<(), ProtectError> {
        let mut stack: Vec<String> = Vec::new();
        let mut rest = xml;
        while let Some(open_pos) = rest.find('<') {
            let after_lt = &rest[open_pos + 1..];
            let Some(close_pos) = after_lt.find('>') else {
                return Err(ProtectError::InvalidInput("unclosed XML tag".to_owned()));
            };
            let tag_body = after_lt[..close_pos].trim();
            if let Some(closing_name) = tag_body.strip_prefix('/') {
                let expected = stack.pop().ok_or_else(|| {
                    ProtectError::InvalidInput(format!("unexpected closing tag </{closing_name}>"))
                })?;
                if expected != closing_name {
                    return Err(ProtectError::InvalidInput(format!(
                        "mismatched tag: expected </{expected}>, got </{closing_name}>"
                    )));
                }
            } else if !tag_body.ends_with('/') {
                let tag_name = tag_body
                    .split_whitespace()
                    .next()
                    .ok_or_else(|| ProtectError::InvalidInput("empty XML tag".to_owned()))?;
                stack.push(tag_name.to_owned());
            }
            rest = &after_lt[close_pos + 1..];
        }
        if !stack.is_empty() {
            return Err(ProtectError::InvalidInput(format!(
                "unclosed tags remaining: {stack:?}"
            )));
        }
        Ok(())
    }

    #[test]
    fn generates_valid_deterministic_svg_for_multi_bus_network() -> Result<(), ProtectError> {
        let net = sample_multi_bus_network()?;
        let opts = SldOptions {
            width_px: 1200.0,
            height_px: 800.0,
            title: "Industrial Substation & Feeder SLD".to_owned(),
        };

        let svg1 = generate_sld_svg(&net, &opts)?;
        let svg2 = generate_sld_svg(&net, &opts)?;
        assert_eq!(svg1, svg2);

        assert!(svg1.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg1.trim_end().ends_with("</svg>"));
        verify_well_formed_xml_tags(&svg1)?;

        // Every bus name, branch, generator, transformer symbol, breaker, and load is present
        for bus in net.buses.values() {
            assert!(svg1.contains(&bus.name));
        }
        assert!(svg1.contains("T1 Dyn11 20.0 MVA"));
        assert!(svg1.contains("T2 Dyn11 2.5 MVA"));
        assert!(svg1.contains("L3 5.0 MVA"));
        assert!(svg1.contains("G1 (3.0 MVA)"));
        assert!(svg1.contains("LD1 1.20 MW"));
        assert!(svg1.contains("LD2 0.85 MW"));
        // Escaped title and network name ampersands
        assert!(svg1.contains("Industrial Substation &amp; Feeder SLD"));
        assert!(svg1.contains("Plant Substation &lt;A&amp;B&gt;"));
        // IEC 60617 symbols and title block
        assert!(svg1.contains("class=\"grid-wave\""));
        assert!(svg1.contains("class=\"xfmr\""));
        assert!(svg1.contains("class=\"bus\""));
        assert!(svg1.contains("class=\"breaker\""));
        assert!(svg1.contains("id=\"title-block\""));

        Ok(())
    }

    #[test]
    fn diagram_spec_topological_layering_and_finite_coordinates() -> Result<(), ProtectError> {
        let net = sample_multi_bus_network()?;
        let spec = SldDiagramSpec::from_network(&net, &SldOptions::default())?;

        // All coordinates and dimensions must be finite and non-NaN.
        for node in &spec.nodes {
            assert!(node.x.is_finite(), "non-finite x on {}", node.id);
            assert!(node.y.is_finite(), "non-finite y on {}", node.id);
            assert!(node.width.is_finite() && node.width > 0.0);
            assert!(node.height.is_finite() && node.height > 0.0);
        }
        for edge in &spec.edges {
            assert!(edge.points.len() >= 2);
            for &(px, py) in &edge.points {
                assert!(px.is_finite() && py.is_finite());
            }
        }

        // Verify all 7 SldNodeKind variants are represented in this substation network.
        for kind in [
            SldNodeKind::SourceGrid,
            SldNodeKind::Transformer,
            SldNodeKind::Busbar,
            SldNodeKind::Breaker,
            SldNodeKind::CableFeeder,
            SldNodeKind::Load,
            SldNodeKind::Generator,
        ] {
            assert!(
                spec.nodes.iter().any(|n| n.kind == kind),
                "missing node kind {kind:?}"
            );
        }

        // Topological vertical ordering: SourceGrid < HV Bus (1) < MV Bus (2) < LV Bus (3) < Load (1)
        let find_node = |id: &str| {
            spec.nodes
                .iter()
                .find(|n| n.id == id)
                .ok_or_else(|| ProtectError::InvalidInput(format!("missing node {id}")))
        };
        let grid = find_node("grid-1")?;
        let bus1 = find_node("bus-1")?;
        let xfmr1 = find_node("branch-1")?;
        let bus2 = find_node("bus-2")?;
        let bus3 = find_node("bus-3")?;
        let load1 = find_node("load-1")?;

        assert!(grid.layer < bus1.layer);
        assert!(bus1.layer < xfmr1.layer);
        assert!(xfmr1.layer < bus2.layer);
        assert!(bus2.layer < bus3.layer);
        assert!(bus3.layer < load1.layer);

        assert!(grid.y < bus1.y);
        assert!(bus1.y < xfmr1.y);
        assert!(xfmr1.y < bus2.y);
        assert!(bus2.y < bus3.y);
        assert!(bus3.y < load1.y);

        // export_sld_svg is deterministic and emits cable kV/kVA/A ratings.
        let exported_1 = export_sld_svg(&net, "Main Substation SLD")?;
        let exported_2 = export_sld_svg(&net, "Main Substation SLD")?;
        assert_eq!(exported_1, exported_2);
        verify_well_formed_xml_tags(&exported_1)?;
        assert!(exported_1.contains("kVA"));
        assert!(exported_1.contains("kV"));
        assert!(exported_1.contains(" A"));
        assert!(exported_1.contains("IEC 60617 SLD"));

        Ok(())
    }

    #[test]
    fn renders_power_flow_annotations_and_rejects_invalid_options() -> Result<(), ProtectError> {
        let net = sample_multi_bus_network()?;
        let flow = PowerFlowResult {
            converged: true,
            iterations: 3,
            max_mismatch_pu: 1e-10,
            buses: vec![BusResult {
                bus_id: BusId(3),
                v_mag_pu: 0.982,
                v_ang_rad: -0.02,
                p_net_mw: -1.2,
                q_net_mvar: -0.5,
            }],
            branches: vec![BranchFlowResult {
                branch_id: BranchId(3),
                p_from_mw: 0.86,
                q_from_mvar: 0.31,
                p_to_mw: -0.85,
                q_to_mvar: -0.30,
                s_max_mva: 0.92,
                loading_pct: 18.4,
                p_loss_mw: 0.01,
            }],
            total_loss_mw: 0.01,
            slack_p_mw: 0.6,
            slack_q_mvar: 0.4,
        };
        let opts = SldOptions::default();
        let svg = generate_sld_svg_with_flow(&net, &flow, &opts)?;
        verify_well_formed_xml_tags(&svg)?;
        assert!(svg.contains("0.982 pu"));
        assert!(svg.contains("L3 5.0 MVA 18%"));

        let bad_opts = SldOptions {
            width_px: 0.0,
            height_px: 800.0,
            title: "Bad".to_owned(),
        };
        assert!(matches!(
            generate_sld_svg(&net, &bad_opts),
            Err(ProtectError::InvalidInput(_))
        ));

        // Parallel branch, same-layer tie line, and out-of-service branch render cleanly
        let mut meshed = sample_multi_bus_network()?;
        meshed.add_branch(Branch {
            id: BranchId(4),
            from: BusId(3),
            to: BusId(4),
            kind: BranchKind::Line {
                r_pu: 0.03,
                x_pu: 0.04,
                b_charging_pu: 0.0,
                r0_pu: 0.09,
                x0_pu: 0.12,
                rating_mva: 2.0,
            },
            in_service: false,
        })?;
        meshed.add_branch(Branch {
            id: BranchId(5),
            from: BusId(2),
            to: BusId(4),
            kind: BranchKind::Line {
                r_pu: 0.02,
                x_pu: 0.03,
                b_charging_pu: 0.001,
                r0_pu: 0.06,
                x0_pu: 0.09,
                rating_mva: 5.0,
            },
            in_service: true,
        })?;
        let meshed_svg = generate_sld_svg(&meshed, &opts)?;
        verify_well_formed_xml_tags(&meshed_svg)?;
        assert!(meshed_svg.contains("line-open"));
        assert!(meshed_svg.contains("breaker-open"));
        assert!(meshed_svg.contains("L4 2.0 MVA"));
        assert!(meshed_svg.contains("L5 5.0 MVA"));

        Ok(())
    }
}
