<div align="center">

# electr

<h3>A pure-Rust electrical engineering library. Fast, accurate, and GPU-ready.</h3>

<p>
Power network modeling, AC power flow and IEC 60909 fault analysis on <a href="https://github.com/ml-rust/numr">numr</a>, plus cable sizing, protection coordination, and single-line diagram SVG export.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#quick-start"><strong>Example</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://github.com/ml-rust/electr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/electr/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/electr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/electr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/electr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

`electr` is a pure-Rust power systems and electrical design library for building network analysis, protection, and building-services tools without C or Fortran solver dependencies.

- Models buses, lines, cables, transformers, generators, loads, and shunts with clean conversions between real-world units and per-unit values.
- Runs steady-state AC power flow (Polar Newton-Raphson) and IEC 60909 short-circuit checks across CPU, CUDA, or WebGPU via [numr](https://github.com/ml-rust/numr).
- Checks cable sizing and voltage drop using JSON cable and ambient derating tables, coordinates inverse-time overcurrent relays, and exports single-line diagrams to SVG.

Not supported yet:

- Time-domain electromagnetic transient simulation.
- Harmonic power flow and arc-flash incident energy modeling.
- Unbalanced three-phase distribution load flow (three-phase, single-line-to-ground, line-to-line, and double-line-to-ground faults are handled through sequence networks).

## Crates

| Crate | What it does |
| --- | --- |
| [`electr-core`](crates/electr-core) | Power network model (buses, cables, transformers, generators, loads, shunts), per-unit math, and JSON cable tables |
| [`electr-flow`](crates/electr-flow) | Bus admittance matrix assembly and Polar Newton-Raphson AC power flow on `numr` |
| [`electr-fault`](crates/electr-fault) | IEC 60909 balanced and unbalanced short-circuit analysis using positive, negative, and zero sequence networks on `numr` |
| [`electr-protect`](crates/electr-protect) | Cable sizing and voltage-drop checks, IEC 60255 overcurrent relay curves and coordination, and SVG single-line diagrams |

## Backends

| Runtime | Feature | Precision | Notes |
| --- | --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) or `--no-default-features` | `F64`, `F32` | Default backend; `F64` recommended for power flow conditioning |
| `CudaRuntime` | `cuda` | `F64`, `F32` | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | `F32` | Vulkan, Metal, and DirectX 12 via `numr/wgpu` |

## Quick Start

Requires Rust 1.95 or newer.

Build a two-bus network, run an AC power flow solve, and inspect the receiving bus voltage:

```rust
use electr::core::{Branch, BranchId, BranchKind, Bus, BusId, BusKind, Load, LoadId, PowerNetwork};
use electr::flow::{PowerFlowOptions, solve_newton_raphson};
use numr::dtype::DType;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::Runtime;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net = PowerNetwork::new("2-Bus", 100.0, 50.0);
    net.add_bus(Bus::new(BusId(1), "Grid", BusKind::Slack, 110.0))?;
    net.add_bus(Bus::new(BusId(2), "Substation", BusKind::Pq, 110.0))?;
    net.add_branch(Branch {
        id: BranchId(1),
        from: BusId(1),
        to: BusId(2),
        kind: BranchKind::Line {
            r_pu: 0.02,
            x_pu: 0.08,
            b_shunt_pu: 0.0,
            r0_pu: 0.06,
            x0_pu: 0.24,
            b0_shunt_pu: 0.0,
        },
        rating_mva: 100.0,
        in_service: true,
    })?;
    net.add_load(Load {
        id: LoadId(1),
        bus: BusId(2),
        p_mw: 50.0,
        q_mvar: 20.0,
        diversity_factor: 1.0,
    })?;

    let client = CpuRuntime::default_client(&CpuDevice::new());
    let res = solve_newton_raphson::<CpuRuntime>(
        &client,
        &net,
        DType::F64,
        &PowerFlowOptions::default(),
    )?;
    println!("bus 2 voltage: {:.4} pu", res.buses[1].v_mag_pu);
    Ok(())
}
```

## Building from Source

```bash
git clone https://github.com/ml-rust/electr.git
cd electr
cargo nextest run --workspace
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
