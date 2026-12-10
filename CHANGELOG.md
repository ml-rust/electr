# Changelog

All notable changes to `electr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`electr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2026-12-10

### Added

- `panels`: Summarize per-phase demand, current, and imbalance for an existing phase assignment without re-running LPT balancing. Call `electr::summarize_panel_phases` with your circuits, phase assignments, and line-to-line voltage.

## [0.2.1] - 2026-12-10

### Added

- `panels`: Panels get three-phase load balancing with per-phase demand, current, and imbalance results. Call `electr::balance_panel_phases` with your circuit loads and the line-to-line voltage.

## [0.2.0] - 2026-12-05

### Added

- `electr-protect`: add `SldNodeKind`, `SldNode`, `SldEdge`, `SldDiagramSpec`, and `export_sld_svg` for layered BFS topological Single-Line Diagram layout with IEC 60617 symbols, circuit breakers, orthogonal non-crossing feeders, cable ratings, and title block; re-export from `electr`.
- `electr-fault`: add `iec60909_kappa`, `iec60909_dc_thermal_factor`, `iec60909_thermal_current_ka`, and `FaultResult::thermal_equivalent_current_ka` for IEC 60909 thermal equivalent short-circuit current.
- `benchmarks`: add IEEE Stagg & El-Abiad 5-bus Newton-Raphson power flow benchmark and IEC 60909 worked transformer and feeder fault benchmark integration tests.

## [0.1.0] - 2026-12-04

### Added

- `workspace`: initial pure-Rust electrical engineering library (`electr-core`, `electr-flow`, `electr-fault`, `electr-protect`) with power network modeling, Newton-Raphson AC power flow on `numr`, IEC 60909 sequence short-circuit analysis, cable sizing, relay coordination, and SLD SVG export.

[Unreleased]: https://github.com/ml-rust/electr/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/ml-rust/electr/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ml-rust/electr/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ml-rust/electr/releases/tag/v0.2.0
