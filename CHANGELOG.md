# Changelog

## 0.2.0

- `electr-protect`: add `SldNodeKind`, `SldNode`, `SldEdge`, `SldDiagramSpec`, and `export_sld_svg` for layered BFS topological Single-Line Diagram layout with IEC 60617 symbols, circuit breakers, orthogonal non-crossing feeders, cable ratings, and title block; re-export from `electr`.
- `electr-fault`: add `iec60909_kappa`, `iec60909_dc_thermal_factor`, `iec60909_thermal_current_ka`, and `FaultResult::thermal_equivalent_current_ka` for IEC 60909 thermal equivalent short-circuit current.
- `benchmarks`: add IEEE Stagg & El-Abiad 5-bus Newton-Raphson power flow benchmark and IEC 60909 worked transformer and feeder fault benchmark integration tests.

## 0.1.0

- `workspace`: initial pure-Rust electrical engineering library (`electr-core`, `electr-flow`, `electr-fault`, `electr-protect`) with power network modeling, Newton-Raphson AC power flow on `numr`, IEC 60909 sequence short-circuit analysis, cable sizing, relay coordination, and SLD SVG export.
