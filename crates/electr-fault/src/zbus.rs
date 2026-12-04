//! Sequence bus impedance matrices (`Z_1`, `Z_2`, `Z_0`) inverted on `numr::Runtime`.

use std::collections::{BTreeMap, VecDeque};

use electr_core::{BranchKind, BusId, Complex64, ElectrError, PowerNetwork};
use electr_flow::{SequenceKind, YBus, assemble_sequence_ybus};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{FaultError, map_solve_error};

/// Impedance sentinel representing an open circuit to ground in ungrounded sequence islands.
pub(crate) const OPEN_CIRCUIT_Z: Complex64 = Complex64::new(f64::INFINITY, f64::INFINITY);

/// Dense row-major `n x n` positive-, negative-, and zero-sequence bus impedance matrices
/// (`Z_1`, `Z_2`, `Z_0`) in per-unit on the network MVA base.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceZBus {
    /// Ordered bus identifiers corresponding to matrix rows and columns `0..n`.
    pub bus_ids: Vec<BusId>,
    /// Mapping from [`BusId`] to dense matrix row and column index.
    pub bus_index: BTreeMap<BusId, usize>,
    /// Row-major `n x n` positive-sequence impedance matrix `Z_1` in per-unit.
    pub z1: Vec<Complex64>,
    /// Row-major `n x n` negative-sequence impedance matrix `Z_2` in per-unit.
    pub z2: Vec<Complex64>,
    /// Row-major `n x n` zero-sequence impedance matrix `Z_0` in per-unit.
    ///
    /// Buses in zero-sequence islands isolated from ground carry infinite diagonal entries
    /// (`Complex64::new(f64::INFINITY, f64::INFINITY)`).
    pub z0: Vec<Complex64>,
}

impl SequenceZBus {
    /// Returns the matrix dimension `n` (number of buses).
    #[must_use]
    pub fn len(&self) -> usize {
        self.bus_ids.len()
    }

    /// Returns `true` when the impedance matrices contain zero buses.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bus_ids.is_empty()
    }

    /// Returns `Z_seq[row, col]` in per-unit for `sequence`, or `None` if indices exceed `n`.
    #[must_use]
    pub fn get(&self, sequence: SequenceKind, row: usize, col: usize) -> Option<Complex64> {
        let n = self.len();
        if row >= n || col >= n {
            return None;
        }
        self.matrix(sequence).get(row * n + col).copied()
    }

    /// Returns the driving-point Thevenin impedance `Z_seq[k, k]` in per-unit at `bus`.
    pub fn driving_point(
        &self,
        sequence: SequenceKind,
        bus: BusId,
    ) -> Result<Complex64, FaultError> {
        let idx = self
            .bus_index
            .get(&bus)
            .copied()
            .ok_or(ElectrError::BusNotFound(bus))?;
        self.get(sequence, idx, idx)
            .ok_or_else(|| FaultError::InvalidFaultInput(format!("bus index {idx} out of bounds")))
    }

    pub(crate) fn matrix(&self, sequence: SequenceKind) -> &[Complex64] {
        match sequence {
            SequenceKind::Positive => &self.z1,
            SequenceKind::Negative => &self.z2,
            SequenceKind::Zero => &self.z0,
        }
    }
}

/// Builds positive-, negative-, and zero-sequence bus impedance matrices for `network`.
///
/// Assembles `Y_1`, `Y_2`, and `Y_0` via [`assemble_sequence_ybus`], stamps generator and
/// external-grid subtransient admittances (`1 / (j * X_seq)` scaled from `s_rated_mva` to
/// `network.base_mva` when `s_rated_mva > 0`), and inverts each sequence admittance matrix via a
/// real-block `2n x 2n` linear solve on `client`.
///
/// Disconnected or ungrounded zero-sequence islands receive infinite diagonal entries in `Z_0`
/// without failing positive-sequence fault solves.
pub fn build_sequence_zbus<R: Runtime<DType = DType>>(
    client: &R::Client,
    network: &PowerNetwork,
    dtype: DType,
) -> Result<SequenceZBus, FaultError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_float_dtype::<R>(dtype)?;

    let mut y1 = assemble_sequence_ybus(network, SequenceKind::Positive)?;
    let mut y2 = assemble_sequence_ybus(network, SequenceKind::Negative)?;
    let mut y0 = assemble_sequence_ybus(network, SequenceKind::Zero)?;

    let grounds = collect_sequence_grounds(network, &y1)?;
    stamp_generators(network, &mut y1, &mut y2, &mut y0)?;

    let z1 = invert_full_ybus::<R>(client, &y1, &grounds.positive, dtype, "positive")?;
    let z2 = invert_grounded_islands::<R>(client, &y2, &grounds.negative, dtype, "negative")?;
    let z0 = invert_grounded_islands::<R>(client, &y0, &grounds.zero, dtype, "zero")?;

    Ok(SequenceZBus {
        bus_ids: y1.bus_ids,
        bus_index: y1.bus_index,
        z1,
        z2,
        z0,
    })
}

pub(crate) fn validate_float_dtype<R: Runtime<DType = DType>>(
    dtype: DType,
) -> Result<(), FaultError> {
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(FaultError::UnsupportedDType(dtype));
    }
    Ok(())
}

struct SequenceGrounds {
    positive: Vec<bool>,
    negative: Vec<bool>,
    zero: Vec<bool>,
}

fn collect_sequence_grounds(
    network: &PowerNetwork,
    ybus: &YBus,
) -> Result<SequenceGrounds, FaultError> {
    let n = ybus.len();
    let mut grounded_1 = vec![false; n];
    let mut grounded_2 = vec![false; n];
    let mut grounded_0 = vec![false; n];

    for (&bus_id, bus) in &network.buses {
        if bus.shunt_g_pu != 0.0 || bus.shunt_b_pu != 0.0 {
            let idx = lookup_bus_index(ybus, bus_id)?;
            grounded_1[idx] = true;
            grounded_2[idx] = true;
            grounded_0[idx] = true;
        }
    }

    for branch in network.branches.values() {
        if !branch.in_service {
            continue;
        }
        let from_idx = lookup_bus_index(ybus, branch.from)?;
        let to_idx = lookup_bus_index(ybus, branch.to)?;
        match &branch.kind {
            BranchKind::Line { b_charging_pu, .. } => {
                if *b_charging_pu > 0.0 {
                    grounded_1[from_idx] = true;
                    grounded_1[to_idx] = true;
                    grounded_2[from_idx] = true;
                    grounded_2[to_idx] = true;
                }
            }
            BranchKind::Transformer { vector_group, .. } => {
                let (primary, secondary) = parse_vector_group(vector_group)?;
                match (primary, secondary) {
                    (WindingConnection::GroundedWye, WindingConnection::Delta) => {
                        grounded_0[from_idx] = true;
                    }
                    (WindingConnection::Delta, WindingConnection::GroundedWye) => {
                        grounded_0[to_idx] = true;
                    }
                    _ => {}
                }
            }
        }
    }

    for generator in network.generators.values() {
        let idx = lookup_bus_index(ybus, generator.bus)?;
        if generator.xd_subtransient_pu > 0.0 {
            grounded_1[idx] = true;
        }
        if generator.x2_pu > 0.0 {
            grounded_2[idx] = true;
        }
        if generator.x0_pu > 0.0 {
            grounded_0[idx] = true;
        }
    }

    Ok(SequenceGrounds {
        positive: grounded_1,
        negative: grounded_2,
        zero: grounded_0,
    })
}

fn stamp_generators(
    network: &PowerNetwork,
    y1: &mut YBus,
    y2: &mut YBus,
    y0: &mut YBus,
) -> Result<(), FaultError> {
    for generator in network.generators.values() {
        let idx = lookup_bus_index(y1, generator.bus)?;
        let base_scale = if generator.s_rated_mva > 0.0 {
            network.base_mva / generator.s_rated_mva
        } else {
            1.0
        };

        stamp_gen_reactance(y1, idx, generator.xd_subtransient_pu, base_scale)?;
        stamp_gen_reactance(y2, idx, generator.x2_pu, base_scale)?;
        stamp_gen_reactance(y0, idx, generator.x0_pu, base_scale)?;
    }
    Ok(())
}

fn stamp_gen_reactance(
    ybus: &mut YBus,
    bus_idx: usize,
    x_pu: f64,
    base_scale: f64,
) -> Result<(), FaultError> {
    if x_pu <= 0.0 {
        return Ok(());
    }
    let x_sys = x_pu * base_scale;
    let y_gen = Complex64::new(0.0, x_sys).inv()?;
    let n = ybus.len();
    if let Some(diag) = ybus.entries.get_mut(bus_idx * n + bus_idx) {
        *diag += y_gen;
    }
    Ok(())
}

fn lookup_bus_index(ybus: &YBus, bus_id: BusId) -> Result<usize, FaultError> {
    ybus.bus_index
        .get(&bus_id)
        .copied()
        .ok_or_else(|| ElectrError::BusNotFound(bus_id).into())
}

fn invert_full_ybus<R: Runtime<DType = DType>>(
    client: &R::Client,
    ybus: &YBus,
    has_ground_path: &[bool],
    dtype: DType,
    sequence_label: &str,
) -> Result<Vec<Complex64>, FaultError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    if !has_ground_path.iter().any(|&g| g) {
        return Err(FaultError::SingularImpedance(format!(
            "{sequence_label}-sequence network has no reference path (add generator subtransient reactance or bus shunt)"
        )));
    }
    let n = ybus.len();
    invert_dense_complex_matrix::<R>(client, &ybus.entries, n, dtype, sequence_label)
}

fn invert_grounded_islands<R: Runtime<DType = DType>>(
    client: &R::Client,
    ybus: &YBus,
    direct_ground: &[bool],
    dtype: DType,
    sequence_label: &str,
) -> Result<Vec<Complex64>, FaultError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let n = ybus.len();
    let active = grounded_component_buses(ybus, direct_ground);
    let m = active.len();

    let mut z_full = vec![Complex64::ZERO; n * n];
    for i in 0..n {
        z_full[i * n + i] = OPEN_CIRCUIT_Z;
    }
    if m == 0 {
        return Ok(z_full);
    }

    let mut y_sub = vec![Complex64::ZERO; m * m];
    for (sub_r, &orig_r) in active.iter().enumerate() {
        for (sub_c, &orig_c) in active.iter().enumerate() {
            y_sub[sub_r * m + sub_c] = ybus.entries[orig_r * n + orig_c];
        }
    }

    let z_sub = invert_dense_complex_matrix::<R>(client, &y_sub, m, dtype, sequence_label)?;
    for (sub_r, &orig_r) in active.iter().enumerate() {
        for (sub_c, &orig_c) in active.iter().enumerate() {
            z_full[orig_r * n + orig_c] = z_sub[sub_r * m + sub_c];
        }
    }

    Ok(z_full)
}

fn grounded_component_buses(ybus: &YBus, direct_ground: &[bool]) -> Vec<usize> {
    let n = ybus.len();
    let mut visited = vec![false; n];
    let mut active_flag = vec![false; n];
    let mut queue = VecDeque::new();

    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        let mut component = Vec::new();
        let mut component_grounded = false;

        while let Some(u) = queue.pop_front() {
            component.push(u);
            if direct_ground[u] {
                component_grounded = true;
            }
            for v in 0..n {
                if u == v || visited[v] {
                    continue;
                }
                let coupled =
                    ybus.entries[u * n + v].mag() > 0.0 || ybus.entries[v * n + u].mag() > 0.0;
                if coupled {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }

        if component_grounded {
            for idx in component {
                active_flag[idx] = true;
            }
        }
    }

    (0..n).filter(|&idx| active_flag[idx]).collect()
}

fn invert_dense_complex_matrix<R: Runtime<DType = DType>>(
    client: &R::Client,
    entries: &[Complex64],
    dim: usize,
    dtype: DType,
    sequence_label: &str,
) -> Result<Vec<Complex64>, FaultError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    if dim == 0 {
        return Ok(Vec::new());
    }

    let block_dim = 2 * dim;
    let mut real_block = vec![0.0_f64; block_dim * block_dim];
    for r in 0..dim {
        for c in 0..dim {
            let y = entries[r * dim + c];
            if !y.is_finite() {
                return Err(FaultError::SingularImpedance(format!(
                    "{sequence_label}-sequence admittance entry ({r}, {c}) is non-finite"
                )));
            }
            // [[G, -B], [B, G]] * [[R], [X]] = [[I], [0]]
            real_block[r * block_dim + c] = y.re;
            real_block[r * block_dim + (dim + c)] = -y.im;
            real_block[(dim + r) * block_dim + c] = y.im;
            real_block[(dim + r) * block_dim + (dim + c)] = y.re;
        }
    }

    let mut identity = vec![0.0_f64; block_dim * block_dim];
    for i in 0..block_dim {
        identity[i * block_dim + i] = 1.0;
    }

    let device = client.device();
    let a_tensor = upload_float_tensor::<R>(&real_block, &[block_dim, block_dim], dtype, device)?
        .contiguous()?;
    let b_tensor = upload_float_tensor::<R>(&identity, &[block_dim, block_dim], dtype, device)?
        .contiguous()?;

    let sol_tensor = LinearAlgebraAlgorithms::solve(client, &a_tensor, &b_tensor)
        .map_err(|err| map_solve_error(err, sequence_label))?;
    let sol = download_float_vec(&sol_tensor, dtype)?;

    if sol.len() != block_dim * block_dim {
        return Err(FaultError::SingularImpedance(format!(
            "{sequence_label}-sequence solve returned unexpected shape"
        )));
    }

    let mut z_entries = Vec::with_capacity(dim * dim);
    for r in 0..dim {
        for c in 0..dim {
            let re = sol[r * block_dim + c];
            let im = sol[(dim + r) * block_dim + c];
            let z = Complex64::new(re, im);
            if !z.is_finite() {
                return Err(FaultError::SingularImpedance(format!(
                    "{sequence_label}-sequence impedance inversion produced non-finite value"
                )));
            }
            z_entries.push(z);
        }
    }

    Ok(z_entries)
}

fn upload_float_tensor<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, FaultError> {
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&f32_data, shape, device)?)
        }
        other => Err(FaultError::UnsupportedDType(other)),
    }
}

fn download_float_vec<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
    dtype: DType,
) -> Result<Vec<f64>, FaultError> {
    let contig = tensor.contiguous()?;
    match dtype {
        DType::F64 => Ok(contig.try_to_vec::<f64>()?),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>()?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        other => Err(FaultError::UnsupportedDType(other)),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WindingConnection {
    GroundedWye,
    UngroundedWye,
    Delta,
}

fn parse_vector_group(raw: &str) -> Result<(WindingConnection, WindingConnection), FaultError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok((
            WindingConnection::GroundedWye,
            WindingConnection::GroundedWye,
        ));
    }
    if !trimmed.is_ascii() {
        return Err(ElectrError::InvalidParameter(format!(
            "transformer vector group '{raw}' must be ASCII"
        ))
        .into());
    }

    let without_clock = trimmed.trim_end_matches(|c: char| c.is_ascii_digit());
    let (primary, after_primary) = parse_winding_token(without_clock, true).ok_or_else(|| {
        ElectrError::InvalidParameter(format!("invalid transformer vector group '{raw}'"))
    })?;
    let (secondary, remainder) = parse_winding_token(after_primary, false).ok_or_else(|| {
        ElectrError::InvalidParameter(format!("invalid transformer vector group '{raw}'"))
    })?;

    if !remainder.is_empty() {
        return Err(ElectrError::InvalidParameter(format!(
            "invalid transformer vector group '{raw}'"
        ))
        .into());
    }

    Ok((primary, secondary))
}

fn parse_winding_token(
    input: &str,
    require_trailing_winding: bool,
) -> Option<(WindingConnection, &str)> {
    let bytes = input.as_bytes();
    let first = *bytes.first()?;
    match first {
        b'D' | b'd' => Some((WindingConnection::Delta, input.get(1..)?)),
        b'Y' | b'y' | b'Z' | b'z' => {
            let has_neutral = matches!(bytes.get(1), Some(b'N' | b'n'));
            let can_consume_neutral = if require_trailing_winding {
                has_neutral && bytes.len() >= 3
            } else {
                has_neutral
            };
            if can_consume_neutral {
                Some((WindingConnection::GroundedWye, input.get(2..)?))
            } else {
                Some((WindingConnection::UngroundedWye, input.get(1..)?))
            }
        }
        _ => None,
    }
}
