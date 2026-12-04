//! Deterministic hierarchical Single-Line Diagram (SLD) layout and SVG export.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;

use electr_core::{Branch, BranchKind, Bus, BusId, BusKind, Generator, Load, PowerNetwork};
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
    /// Diagram title rendered in the top header.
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

#[derive(Debug, Clone, Copy)]
struct BusLayout {
    x: f64,
    y: f64,
    half_w: f64,
}

/// Generates a deterministic, self-contained SVG Single-Line Diagram from `network`.
///
/// Computes hierarchical vertical layers via BFS starting from the Slack bus and renders
/// busbars, utility/generator sources, line feeders, double-circle transformer symbols,
/// load arrows, and engineering rating labels.
pub fn generate_sld_svg(network: &PowerNetwork, opts: &SldOptions) -> Result<String, ProtectError> {
    render_sld_svg(network, None, opts)
}

/// Generates an SVG Single-Line Diagram annotated with solved bus voltages and branch loadings
/// from `flow`.
pub fn generate_sld_svg_with_flow(
    network: &PowerNetwork,
    flow: &PowerFlowResult,
    opts: &SldOptions,
) -> Result<String, ProtectError> {
    render_sld_svg(network, Some(flow), opts)
}

fn render_sld_svg(
    network: &PowerNetwork,
    flow: Option<&PowerFlowResult>,
    opts: &SldOptions,
) -> Result<String, ProtectError> {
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

    let mut svg = String::with_capacity(8192);
    let w = opts.width_px;
    let h = opts.height_px;

    let _ = writeln!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {w:.1} {h:.1}\" \
         width=\"{w:.1}\" height=\"{h:.1}\">"
    );
    svg.push_str(
        "  <style>\n\
         \x20   .bg { fill: #ffffff; }\n\
         \x20   .title { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 16px; font-weight: 700; fill: #0f172a; }\n\
         \x20   .subtitle { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11px; fill: #475569; }\n\
         \x20   .bus { stroke: #0f172a; stroke-width: 5; stroke-linecap: round; }\n\
         \x20   .line { stroke: #1e293b; stroke-width: 2; fill: none; }\n\
         \x20   .line-open { stroke: #94a3b8; stroke-width: 1.75; stroke-dasharray: 6 4; fill: none; }\n\
         \x20   .xfmr { stroke: #0f766e; stroke-width: 2; fill: none; }\n\
         \x20   .gen { stroke: #1d4ed8; stroke-width: 2; fill: #eff6ff; }\n\
         \x20   .grid { stroke: #0f172a; stroke-width: 2; fill: #e2e8f0; }\n\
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

    // Header
    let header_title = if opts.title.trim().is_empty() {
        network.name.as_str()
    } else {
        opts.title.as_str()
    };
    let _ = writeln!(
        svg,
        "  <text x=\"24.0\" y=\"28.0\" class=\"title\">{}</text>",
        escape_xml(header_title)
    );
    let _ = writeln!(
        svg,
        "  <text x=\"24.0\" y=\"46.0\" class=\"subtitle\">{} | S_base = {:.1} MVA | f = {:.1} Hz</text>",
        escape_xml(&network.name),
        network.base_mva,
        network.freq_hz
    );

    // Group parallel branches by unordered bus pair so multiple circuits stay visually distinct.
    let mut pair_groups: BTreeMap<(BusId, BusId), Vec<&Branch>> = BTreeMap::new();
    for branch in network.branches.values() {
        let key = if branch.from <= branch.to {
            (branch.from, branch.to)
        } else {
            (branch.to, branch.from)
        };
        pair_groups.entry(key).or_default().push(branch);
    }

    svg.push_str("  <g id=\"branches\">\n");
    for group in pair_groups.values() {
        let count = group.len();
        for (idx, branch) in group.iter().enumerate() {
            let from_lay = bus_layout(&bus_layouts, branch.from)?;
            let to_lay = bus_layout(&bus_layouts, branch.to)?;
            let offset = (idx as f64 - 0.5 * (count as f64 - 1.0)) * 28.0;
            let flow_loading = flow_branches.get(&branch.id).map(|bf| bf.loading_pct);
            render_branch(&mut svg, branch, from_lay, to_lay, offset, flow_loading);
        }
    }
    svg.push_str("  </g>\n");

    // Generators grouped by bus
    let mut gens_by_bus: BTreeMap<BusId, Vec<&Generator>> = BTreeMap::new();
    for generator in network.generators.values() {
        gens_by_bus
            .entry(generator.bus)
            .or_default()
            .push(generator);
    }

    svg.push_str("  <g id=\"sources\">\n");
    for (bus_id, bus) in &network.buses {
        let lay = bus_layout(&bus_layouts, *bus_id)?;
        if let Some(bus_gens) = gens_by_bus.get(bus_id) {
            let n = bus_gens.len();
            for (idx, generator) in bus_gens.iter().enumerate() {
                let gx = lay.x + (idx as f64 - 0.5 * (n as f64 - 1.0)) * 36.0;
                render_generator(&mut svg, generator, gx, lay.y);
            }
        } else if bus.kind == BusKind::Slack {
            render_slack_grid(&mut svg, lay.x, lay.y);
        }
    }
    svg.push_str("  </g>\n");

    // Loads grouped by bus
    let mut loads_by_bus: BTreeMap<BusId, Vec<&Load>> = BTreeMap::new();
    for load in network.loads.values() {
        loads_by_bus.entry(load.bus).or_default().push(load);
    }

    svg.push_str("  <g id=\"loads\">\n");
    for (bus_id, bus_loads) in &loads_by_bus {
        let lay = bus_layout(&bus_layouts, *bus_id)?;
        let n = bus_loads.len();
        for (idx, load) in bus_loads.iter().enumerate() {
            let lx = lay.x + (idx as f64 - 0.5 * (n as f64 - 1.0)) * 34.0;
            render_load(&mut svg, load, lx, lay.y);
        }
    }
    svg.push_str("  </g>\n");

    // Busbars rendered last so busbar strokes sit cleanly over terminal junctions
    svg.push_str("  <g id=\"buses\">\n");
    for (bus_id, bus) in &network.buses {
        let lay = bus_layout(&bus_layouts, *bus_id)?;
        let solved_v = flow_buses.get(bus_id).map(|b| b.v_mag_pu);
        render_bus(&mut svg, bus, lay, solved_v);
    }
    svg.push_str("  </g>\n");

    svg.push_str("</svg>\n");
    Ok(svg)
}

fn bus_layout(
    bus_layouts: &BTreeMap<BusId, BusLayout>,
    bus_id: BusId,
) -> Result<BusLayout, ProtectError> {
    bus_layouts.get(&bus_id).copied().ok_or(ProtectError::Core(
        electr_core::ElectrError::BusNotFound(bus_id),
    ))
}

fn compute_hierarchical_layout(
    network: &PowerNetwork,
    width_px: f64,
    height_px: f64,
) -> Result<BTreeMap<BusId, BusLayout>, ProtectError> {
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

    let mut layers: BTreeMap<usize, Vec<BusId>> = BTreeMap::new();
    for (&bus_id, &layer) in &layer_of {
        layers.entry(layer).or_default().push(bus_id);
    }

    let max_layer = layers.keys().copied().max().unwrap_or(0);
    let pad_x = 90.0_f64.min(width_px * 0.14);
    let span_w = (width_px - 2.0 * pad_x).max(width_px * 0.5);
    let left_x = 0.5 * (width_px - span_w);

    let y_start = (height_px * 0.19).clamp(64.0, height_px * 0.35);
    let y_end = (height_px - 76.0).max(y_start + 32.0).min(height_px * 0.88);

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
        let half_w = (slot_w * 0.28).clamp(26.0, 68.0);

        for (pos, &bus_id) in buses_in_layer.iter().enumerate() {
            prev_rank.insert(bus_id, pos);
            let x = if count == 1 {
                0.5 * width_px
            } else {
                left_x + ((pos as f64 + 0.5) / (count as f64)) * span_w
            };
            result.insert(bus_id, BusLayout { x, y, half_w });
        }
    }

    Ok(result)
}

fn render_bus(svg: &mut String, bus: &Bus, lay: BusLayout, solved_v_pu: Option<f64>) {
    let x1 = lay.x - lay.half_w;
    let x2 = lay.x + lay.half_w;
    let _ = writeln!(
        svg,
        "    <line x1=\"{x1:.1}\" y1=\"{:.1}\" x2=\"{x2:.1}\" y2=\"{:.1}\" class=\"bus\"/>",
        lay.y, lay.y
    );

    let kind_tag = match bus.kind {
        BusKind::Slack => "Slack",
        BusKind::Pv => "PV",
        BusKind::Pq => "PQ",
    };
    let lx = x2 + 8.0;
    let _ = writeln!(
        svg,
        "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"label\">{}</text>",
        lay.y - 2.0,
        escape_xml(&bus.name)
    );
    if let Some(v_pu) = solved_v_pu {
        let _ = writeln!(
            svg,
            "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"meta\">{:.2} kV ({kind_tag}) | {v_pu:.3} pu</text>",
            lay.y + 11.0,
            bus.base_kv
        );
    } else {
        let _ = writeln!(
            svg,
            "    <text x=\"{lx:.1}\" y=\"{:.1}\" class=\"meta\">{:.2} kV ({kind_tag})</text>",
            lay.y + 11.0,
            bus.base_kv
        );
    }
}

fn render_slack_grid(svg: &mut String, x: f64, bus_y: f64) {
    let top_y = bus_y - 36.0;
    let _ = writeln!(
        svg,
        "    <line x1=\"{x:.1}\" y1=\"{bus_y:.1}\" x2=\"{x:.1}\" y2=\"{:.1}\" class=\"line\"/>",
        top_y + 12.0
    );
    let _ = writeln!(
        svg,
        "    <rect x=\"{:.1}\" y=\"{:.1}\" width=\"24.0\" height=\"20.0\" rx=\"3\" class=\"grid\"/>",
        x - 12.0,
        top_y - 8.0
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{x:.1}\" y=\"{:.1}\" text-anchor=\"middle\" class=\"meta\">GRID</text>",
        top_y + 5.0
    );
}

fn render_generator(svg: &mut String, generator: &Generator, gx: f64, bus_y: f64) {
    let cy = bus_y - 40.0;
    let r = 13.0;
    let _ = writeln!(
        svg,
        "    <line x1=\"{gx:.1}\" y1=\"{bus_y:.1}\" x2=\"{gx:.1}\" y2=\"{:.1}\" class=\"line\"/>",
        cy + r
    );
    let _ = writeln!(
        svg,
        "    <circle cx=\"{gx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" class=\"gen\"/>"
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{gx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" class=\"sym\">G</text>",
        cy + 4.0
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"meta\">G{} ({:.1} MVA)</text>",
        gx + r + 5.0,
        cy + 3.0,
        generator.id,
        generator.s_rated_mva
    );
}

fn render_load(svg: &mut String, load: &Load, lx: f64, bus_y: f64) {
    let tip_y = bus_y + 32.0;
    let base_y = bus_y + 22.0;
    let _ = writeln!(
        svg,
        "    <line x1=\"{lx:.1}\" y1=\"{bus_y:.1}\" x2=\"{lx:.1}\" y2=\"{base_y:.1}\" class=\"load-stem\"/>"
    );
    let _ = writeln!(
        svg,
        "    <polygon points=\"{:.1},{base_y:.1} {:.1},{base_y:.1} {lx:.1},{tip_y:.1}\" class=\"load-arrow\"/>",
        lx - 5.0,
        lx + 5.0
    );
    let _ = writeln!(
        svg,
        "    <text x=\"{lx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" class=\"meta\">LD{} {:.2} MW</text>",
        tip_y + 12.0,
        load.id,
        load.p_mw
    );
}

fn render_branch(
    svg: &mut String,
    branch: &Branch,
    from: BusLayout,
    to: BusLayout,
    parallel_offset: f64,
    flow_loading_pct: Option<f64>,
) {
    let class = if branch.in_service {
        "line"
    } else {
        "line-open"
    };
    let same_layer = (from.y - to.y).abs() < 1.0;

    let (x1, y1, x2, y2, mx, my) = if same_layer {
        let sx = from.x + parallel_offset * 0.4;
        let ex = to.x + parallel_offset * 0.4;
        let arch_y = from.y - 30.0 - parallel_offset.abs();
        (sx, from.y, ex, to.y, 0.5 * (sx + ex), arch_y)
    } else {
        let sx = (from.x + parallel_offset)
            .clamp(from.x - from.half_w * 0.85, from.x + from.half_w * 0.85);
        let ex = (to.x + parallel_offset).clamp(to.x - to.half_w * 0.85, to.x + to.half_w * 0.85);
        (sx, from.y, ex, to.y, 0.5 * (sx + ex), 0.5 * (from.y + to.y))
    };

    match &branch.kind {
        BranchKind::Line { rating_mva, .. } => {
            if same_layer {
                let _ = writeln!(
                    svg,
                    "    <path d=\"M {x1:.1} {y1:.1} L {x1:.1} {my:.1} L {x2:.1} {my:.1} L {x2:.1} {y2:.1}\" class=\"{class}\"/>"
                );
            } else {
                let _ = writeln!(
                    svg,
                    "    <line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" class=\"{class}\"/>"
                );
            }
            let label = format_branch_label("L", branch.id.0, *rating_mva, None, flow_loading_pct);
            let _ = writeln!(
                svg,
                "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
                mx + 6.0,
                my - 4.0,
                escape_xml(&label)
            );
        }
        BranchKind::Transformer {
            rating_mva,
            vector_group,
            ..
        } => {
            let (ux, uy) = if same_layer {
                let dir = if x2 >= x1 { 1.0 } else { -1.0 };
                (dir, 0.0)
            } else {
                let dx = x2 - x1;
                let dy = y2 - y1;
                let dist = dx.hypot(dy).max(1.0);
                (dx / dist, dy / dist)
            };

            let r = 10.0;
            let sep = 6.0;
            let gap = r + sep;
            let c1x = mx - sep * ux;
            let c1y = my - sep * uy;
            let c2x = mx + sep * ux;
            let c2y = my + sep * uy;
            let g1x = mx - gap * ux;
            let g1y = my - gap * uy;
            let g2x = mx + gap * ux;
            let g2y = my + gap * uy;

            if same_layer {
                let _ = writeln!(
                    svg,
                    "    <path d=\"M {x1:.1} {y1:.1} L {x1:.1} {my:.1} L {g1x:.1} {g1y:.1}\" class=\"{class}\"/>"
                );
                let _ = writeln!(
                    svg,
                    "    <path d=\"M {g2x:.1} {g2y:.1} L {x2:.1} {my:.1} L {x2:.1} {y2:.1}\" class=\"{class}\"/>"
                );
            } else {
                let _ = writeln!(
                    svg,
                    "    <line x1=\"{x1:.1}\" y1=\"{y1:.1}\" x2=\"{g1x:.1}\" y2=\"{g1y:.1}\" class=\"{class}\"/>"
                );
                let _ = writeln!(
                    svg,
                    "    <line x1=\"{g2x:.1}\" y1=\"{g2y:.1}\" x2=\"{x2:.1}\" y2=\"{y2:.1}\" class=\"{class}\"/>"
                );
            }

            // Interlocking double-circle transformer symbol
            let _ = writeln!(
                svg,
                "    <circle cx=\"{c1x:.1}\" cy=\"{c1y:.1}\" r=\"{r:.1}\" class=\"xfmr\"/>"
            );
            let _ = writeln!(
                svg,
                "    <circle cx=\"{c2x:.1}\" cy=\"{c2y:.1}\" r=\"{r:.1}\" class=\"xfmr\"/>"
            );

            let label = format_branch_label(
                "T",
                branch.id.0,
                *rating_mva,
                Some(vector_group.as_str()),
                flow_loading_pct,
            );
            let _ = writeln!(
                svg,
                "    <text x=\"{:.1}\" y=\"{:.1}\" class=\"meta\">{}</text>",
                mx + r + 8.0,
                my + 4.0,
                escape_xml(&label)
            );
        }
    }
}

fn format_branch_label(
    prefix: &str,
    id: u32,
    rating_mva: f64,
    vector_group: Option<&str>,
    flow_loading_pct: Option<f64>,
) -> String {
    let mut parts = vec![format!("{prefix}{id}")];
    if let Some(vg) = vector_group
        && !vg.trim().is_empty()
    {
        parts.push(vg.trim().to_owned());
    }
    if rating_mva > 0.0 {
        parts.push(format!("{rating_mva:.1} MVA"));
    }
    if let Some(loading) = flow_loading_pct {
        parts.push(format!("{loading:.0}%"));
    }
    parts.join(" ")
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

    use super::{SldOptions, generate_sld_svg, generate_sld_svg_with_flow};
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

        // Every bus name, branch, generator, transformer symbol, and load is present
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
        assert!(meshed_svg.contains("L4 2.0 MVA"));
        assert!(meshed_svg.contains("L5 5.0 MVA"));

        Ok(())
    }
}
