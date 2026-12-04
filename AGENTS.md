# AGENTS.md

Workspace rules for `electr` — pure-Rust electrical engineering library on `numr`.

## Architectural Invariants

- **Zero `unsafe`**: `unsafe_code = "forbid"` across the entire workspace.
- **Strict lint policy**: `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, and `unreachable` are `"deny"`; `missing_docs` is `"warn"`. Return typed errors everywhere.
- **Wiring-only module roots**: `lib.rs` and `mod.rs` files contain only module declarations and `pub use` re-exports — never implementations, structs, or tests.
- **Canonical SI & per-unit system**: `electr-core` stores electrical quantities in base SI units (V, A, W, var, VA, ohm, S, Hz, K, m) and provides deterministic conversions to and from the per-unit system (`S_base`, `V_base`).
- **Multi-runtime & multi-DType (`numr`)**: Implement Y-bus assembly, AC power flow (`electr-flow`), and sequence Z-bus short-circuit solvers (`electr-fault`) generic over `R: numr::Runtime` (CPU, CUDA, WGPU) and `F64`/`F32` (`F64` primary for ill-conditioned networks; `F32` for GPU preview).
- **Config-driven cable & protection tables**: `electr-core` and `electr-protect` load conductor impedance, ampacity, ambient/grouping derating tables, and relay parameters from JSON config packs. Never hardcode country or jurisdiction defaults.
- **Analytical verification gates**: Gate power flow on IEEE 9/14/30-bus reference solutions and IEC 60909 fault calculations on closed-form sequence network benchmarks before large-network runs.

## Public Repo Hygiene

- Never put internal plans, research notes, strategic direction, or dev logs in `README.md`, `docs/`, code comments, or commits. Keep them in gitignored `research/`, `plans/`, or `devlog/`.
- Commit `Cargo.lock` only when resolved against published crates.io versions. Never commit a `Cargo.lock` generated with local `.cargo/config.toml` `[patch.crates-io]` overrides, `.cargo/config.toml`, machine-local paths, or downstream deployment details.

## Build & Test

- Copy `.cargo/config.toml.example` to `.cargo/config.toml` for local sibling `numr` paths.
- Check before committing:
  - `cargo fmt --all --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo doc --workspace --no-deps` (with `RUSTDOCFLAGS="-D warnings"`)
  - `cargo nextest run --workspace --all-targets`
  - `cargo test --workspace --doc`
