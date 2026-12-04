//! Polar Newton-Raphson AC power flow solver running on `numr::Runtime`.

use electr_core::{
    Branch, BranchId, BranchKind, BusId, BusKind, Complex64, ElectrError, PowerNetwork,
};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{FlowError, map_solve_error};
use crate::ybus::{YBus, assemble_ybus, line_pi_admittance, transformer_two_port};

/// Configuration parameters controlling Newton-Raphson AC power flow execution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowerFlowOptions {
    /// Maximum cumulative Newton-Raphson iterations permitted.
    pub max_iterations: usize,
    /// Convergence threshold on maximum absolute active and reactive power mismatch in per-unit.
    pub tolerance_pu: f64,
    /// Whether generator reactive power limits (`q_min_mvar..=q_max_mvar`) are enforced on PV buses.
    pub enforce_q_limits: bool,
}

impl Default for PowerFlowOptions {
    fn default() -> Self {
        Self {
            max_iterations: 50,
            tolerance_pu: 1e-8,
            enforce_q_limits: true,
        }
    }
}

/// Converged steady-state electrical quantities at a single bus.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BusResult {
    /// Bus identifier.
    pub bus_id: BusId,
    /// Solved voltage magnitude in per-unit.
    pub v_mag_pu: f64,
    /// Solved voltage phase angle in radians.
    pub v_ang_rad: f64,
    /// Net active power injected into the network at this bus (`P_gen - P_load`) in MW.
    pub p_net_mw: f64,
    /// Net reactive power injected into the network at this bus (`Q_gen - Q_load`) in Mvar.
    pub q_net_mvar: f64,
}

/// Steady-state active/reactive power flows, losses, and thermal loading of a branch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BranchFlowResult {
    /// Branch identifier.
    pub branch_id: BranchId,
    /// Active power leaving the `from` bus into the branch in MW.
    pub p_from_mw: f64,
    /// Reactive power leaving the `from` bus into the branch in Mvar.
    pub q_from_mvar: f64,
    /// Active power leaving the `to` bus into the branch in MW.
    pub p_to_mw: f64,
    /// Reactive power leaving the `to` bus into the branch in Mvar.
    pub q_to_mvar: f64,
    /// Maximum apparent power magnitude `max(|S_from|, |S_to|)` in MVA.
    pub s_max_mva: f64,
    /// Thermal loading percentage relative to branch `rating_mva` (`0.0` when unrated).
    pub loading_pct: f64,
    /// Active power dissipated in the branch (`p_from_mw + p_to_mw`) in MW.
    pub p_loss_mw: f64,
}

/// Complete AC power flow solution across all buses and branches.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerFlowResult {
    /// Whether mismatch tolerances (and any enforced reactive power limits) converged.
    pub converged: bool,
    /// Total Newton-Raphson iterations executed.
    pub iterations: usize,
    /// Final maximum absolute per-unit active/reactive power mismatch.
    pub max_mismatch_pu: f64,
    /// Per-bus voltage and net power injection results ordered by [`BusId`].
    pub buses: Vec<BusResult>,
    /// Per-branch power flow, thermal loading, and loss results ordered by [`BranchId`].
    pub branches: Vec<BranchFlowResult>,
    /// Total active power losses summed across all in-service branches in MW.
    pub total_loss_mw: f64,
    /// Total slack bus generator active power output in MW.
    pub slack_p_mw: f64,
    /// Total slack bus generator reactive power output in Mvar.
    pub slack_q_mvar: f64,
}

struct BusPowerSpecs {
    slack_idx: usize,
    original_kinds: Vec<BusKind>,
    active_kinds: Vec<BusKind>,
    p_load_mw: Vec<f64>,
    q_load_mvar: Vec<f64>,
    q_min_mvar: Vec<f64>,
    q_max_mvar: Vec<f64>,
    has_gen: Vec<bool>,
    p_spec_pu: Vec<f64>,
    q_spec_pu: Vec<f64>,
    v_mag: Vec<f64>,
    v_ang: Vec<f64>,
}

/// Solves AC power flow for `network` in polar coordinates via Newton-Raphson on `client`.
///
/// Builds the positive-sequence `Y_bus` admittance matrix, forms the exact analytic polar
/// Jacobian `[J1 (dP/dtheta), J2 (dP/dV); J3 (dQ/dtheta), J4 (dQ/dV)]`, and solves each
/// linearized update `J * dx = mismatch` via [`LinearAlgebraAlgorithms::solve`] in `dtype`
/// (`DType::F64` or `DType::F32` when supported by `R`).
pub fn solve_newton_raphson<R: Runtime<DType = DType>>(
    client: &R::Client,
    network: &PowerNetwork,
    dtype: DType,
    options: &PowerFlowOptions,
) -> Result<PowerFlowResult, FlowError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    if !matches!(dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(dtype) {
        return Err(FlowError::UnsupportedDType(dtype));
    }
    if !options.tolerance_pu.is_finite() || options.tolerance_pu <= 0.0 {
        return Err(ElectrError::InvalidParameter(format!(
            "tolerance_pu must be finite and positive, got {}",
            options.tolerance_pu
        ))
        .into());
    }

    let ybus = assemble_ybus(network)?;
    let n = ybus.len();
    let mut specs = build_bus_specs(network, &ybus)?;
    let device = client.device();

    let mut total_iterations = 0usize;
    let mut p_calc = vec![0.0_f64; n];
    let mut q_calc = vec![0.0_f64; n];

    let final_mismatch = loop {
        let (theta_buses, v_buses) = collect_unknown_buses(&specs.active_kinds);
        let nt = theta_buses.len();
        let nv = v_buses.len();
        let dim = nt + nv;

        let pass_mismatch = loop {
            evaluate_injections(&ybus, &specs.v_mag, &specs.v_ang, &mut p_calc, &mut q_calc);
            let rhs = build_mismatch_vector(
                &theta_buses,
                &v_buses,
                &specs.p_spec_pu,
                &specs.q_spec_pu,
                &p_calc,
                &q_calc,
            );
            let max_mismatch = rhs.iter().fold(0.0_f64, |acc, &val| acc.max(val.abs()));
            if !max_mismatch.is_finite() {
                return Err(FlowError::SingularJacobian);
            }

            if max_mismatch <= options.tolerance_pu {
                break max_mismatch;
            }
            if total_iterations >= options.max_iterations {
                return Err(FlowError::DidNotConverge {
                    iterations: total_iterations,
                    max_mismatch_pu: max_mismatch,
                });
            }

            let jacobian = assemble_jacobian(
                &ybus,
                &theta_buses,
                &v_buses,
                (&specs.v_mag, &specs.v_ang),
                &p_calc,
                &q_calc,
            );

            let j_tensor =
                upload_float_tensor::<R>(&jacobian, &[dim, dim], dtype, device)?.contiguous()?;
            let rhs_tensor = upload_float_tensor::<R>(&rhs, &[dim], dtype, device)?.contiguous()?;
            let dx_tensor = LinearAlgebraAlgorithms::solve(client, &j_tensor, &rhs_tensor)
                .map_err(map_solve_error)?;
            let dx = download_float_vec(&dx_tensor, dtype)?;

            if dx.len() != dim || dx.iter().any(|val| !val.is_finite()) {
                return Err(FlowError::SingularJacobian);
            }

            for (row, &bus_idx) in theta_buses.iter().enumerate() {
                specs.v_ang[bus_idx] += dx[row];
            }
            for (row, &bus_idx) in v_buses.iter().enumerate() {
                specs.v_mag[bus_idx] += dx[nt + row];
                if !specs.v_mag[bus_idx].is_finite() || specs.v_mag[bus_idx] <= 1e-6 {
                    return Err(FlowError::DidNotConverge {
                        iterations: total_iterations + 1,
                        max_mismatch_pu: max_mismatch,
                    });
                }
            }

            total_iterations += 1;
        };

        if !options.enforce_q_limits
            || !enforce_pv_q_limits(&mut specs, &q_calc, network.base_mva, options)
        {
            break pass_mismatch;
        }
    };

    evaluate_injections(&ybus, &specs.v_mag, &specs.v_ang, &mut p_calc, &mut q_calc);
    build_power_flow_result(
        network,
        &ybus,
        &specs,
        &p_calc,
        &q_calc,
        total_iterations,
        final_mismatch,
    )
}

fn build_bus_specs(network: &PowerNetwork, ybus: &YBus) -> Result<BusPowerSpecs, FlowError> {
    let n = ybus.len();
    let mut slack_idx: Option<usize> = None;
    let mut original_kinds = Vec::with_capacity(n);
    let mut v_mag = Vec::with_capacity(n);
    let mut v_ang = Vec::with_capacity(n);

    for (idx, bus) in network.buses.values().enumerate() {
        if bus.kind == BusKind::Slack {
            slack_idx = Some(idx);
        }
        original_kinds.push(bus.kind);
        v_mag.push(bus.v_mag_pu);
        v_ang.push(bus.v_ang_rad);
    }
    let slack_idx = slack_idx.ok_or(ElectrError::NoSlackBus)?;

    let mut p_gen_mw = vec![0.0_f64; n];
    let mut q_gen_sched_mvar = vec![0.0_f64; n];
    let mut q_min_mvar = vec![0.0_f64; n];
    let mut q_max_mvar = vec![0.0_f64; n];
    let mut has_gen = vec![false; n];
    let mut first_gen_v_set: Vec<Option<f64>> = vec![None; n];

    for generator in network.generators.values() {
        let idx = ybus
            .bus_index
            .get(&generator.bus)
            .copied()
            .ok_or(ElectrError::BusNotFound(generator.bus))?;
        p_gen_mw[idx] += generator.p_mw;
        q_gen_sched_mvar[idx] += generator.q_mvar;
        q_min_mvar[idx] += generator.q_min_mvar;
        q_max_mvar[idx] += generator.q_max_mvar;
        has_gen[idx] = true;
        if first_gen_v_set[idx].is_none() {
            first_gen_v_set[idx] = Some(generator.v_set_pu);
        }
    }

    for (idx, &kind) in original_kinds.iter().enumerate() {
        if let Some(v_set) = first_gen_v_set[idx] {
            match kind {
                BusKind::Pv => v_mag[idx] = v_set,
                BusKind::Slack if (v_mag[idx] - 1.0).abs() <= 1e-12 => v_mag[idx] = v_set,
                BusKind::Slack | BusKind::Pq => {}
            }
        }
    }

    let mut p_load_mw = vec![0.0_f64; n];
    let mut q_load_mvar = vec![0.0_f64; n];
    for load in network.loads.values() {
        let idx = ybus
            .bus_index
            .get(&load.bus)
            .copied()
            .ok_or(ElectrError::BusNotFound(load.bus))?;
        p_load_mw[idx] += load.p_mw * load.diversity_factor;
        q_load_mvar[idx] += load.q_mvar * load.diversity_factor;
    }

    let p_spec_pu: Vec<f64> = p_gen_mw
        .iter()
        .zip(p_load_mw.iter())
        .map(|(&pg, &pl)| (pg - pl) / network.base_mva)
        .collect();
    let q_spec_pu: Vec<f64> = q_gen_sched_mvar
        .iter()
        .zip(q_load_mvar.iter())
        .map(|(&qg, &ql)| (qg - ql) / network.base_mva)
        .collect();

    Ok(BusPowerSpecs {
        slack_idx,
        active_kinds: original_kinds.clone(),
        original_kinds,
        p_load_mw,
        q_load_mvar,
        q_min_mvar,
        q_max_mvar,
        has_gen,
        p_spec_pu,
        q_spec_pu,
        v_mag,
        v_ang,
    })
}

fn collect_unknown_buses(active_kinds: &[BusKind]) -> (Vec<usize>, Vec<usize>) {
    let mut theta_buses = Vec::with_capacity(active_kinds.len());
    let mut v_buses = Vec::with_capacity(active_kinds.len());
    for (idx, &kind) in active_kinds.iter().enumerate() {
        match kind {
            BusKind::Slack => {}
            BusKind::Pv => theta_buses.push(idx),
            BusKind::Pq => {
                theta_buses.push(idx);
                v_buses.push(idx);
            }
        }
    }
    (theta_buses, v_buses)
}

fn evaluate_injections(
    ybus: &YBus,
    v_mag: &[f64],
    v_ang: &[f64],
    p_calc: &mut [f64],
    q_calc: &mut [f64],
) {
    let n = ybus.len();
    let phasors: Vec<Complex64> = v_mag
        .iter()
        .zip(v_ang.iter())
        .map(|(&mag, &ang)| Complex64::from_polar(mag, ang))
        .collect();

    for (k, &v_k) in phasors.iter().enumerate() {
        let row = &ybus.entries[k * n..(k + 1) * n];
        let mut current = Complex64::ZERO;
        for (&y_km, &v_m) in row.iter().zip(phasors.iter()) {
            current += y_km * v_m;
        }
        let s_k = v_k * current.conj();
        p_calc[k] = s_k.re;
        q_calc[k] = s_k.im;
    }
}

fn build_mismatch_vector(
    theta_buses: &[usize],
    v_buses: &[usize],
    p_spec_pu: &[f64],
    q_spec_pu: &[f64],
    p_calc: &[f64],
    q_calc: &[f64],
) -> Vec<f64> {
    let mut rhs = Vec::with_capacity(theta_buses.len() + v_buses.len());
    for &bus_idx in theta_buses {
        rhs.push(p_spec_pu[bus_idx] - p_calc[bus_idx]);
    }
    for &bus_idx in v_buses {
        rhs.push(q_spec_pu[bus_idx] - q_calc[bus_idx]);
    }
    rhs
}

fn assemble_jacobian(
    ybus: &YBus,
    theta_buses: &[usize],
    v_buses: &[usize],
    v_polar: (&[f64], &[f64]),
    p_calc: &[f64],
    q_calc: &[f64],
) -> Vec<f64> {
    let (v_mag, v_ang) = v_polar;
    let n = ybus.len();
    let nt = theta_buses.len();
    let nv = v_buses.len();
    let dim = nt + nv;
    let mut jac = vec![0.0_f64; dim * dim];

    for (row, &k) in theta_buses.iter().enumerate() {
        let row_off = row * dim;
        let y_kk = ybus.entries[k * n + k];
        let v_k = v_mag[k];

        // J1: dP_k / dtheta_m
        for (col, &m) in theta_buses.iter().enumerate() {
            jac[row_off + col] = if k == m {
                -q_calc[k] - y_kk.im * v_k * v_k
            } else {
                let y_km = ybus.entries[k * n + m];
                if y_km == Complex64::ZERO {
                    0.0
                } else {
                    let (sin_km, cos_km) = (v_ang[k] - v_ang[m]).sin_cos();
                    v_k * v_mag[m] * (y_km.re * sin_km - y_km.im * cos_km)
                }
            };
        }

        // J2: dP_k / d|V_m|
        for (col, &m) in v_buses.iter().enumerate() {
            jac[row_off + nt + col] = if k == m {
                p_calc[k] / v_k + y_kk.re * v_k
            } else {
                let y_km = ybus.entries[k * n + m];
                if y_km == Complex64::ZERO {
                    0.0
                } else {
                    let (sin_km, cos_km) = (v_ang[k] - v_ang[m]).sin_cos();
                    v_k * (y_km.re * cos_km + y_km.im * sin_km)
                }
            };
        }
    }

    for (row, &k) in v_buses.iter().enumerate() {
        let row_off = (nt + row) * dim;
        let y_kk = ybus.entries[k * n + k];
        let v_k = v_mag[k];

        // J3: dQ_k / dtheta_m
        for (col, &m) in theta_buses.iter().enumerate() {
            jac[row_off + col] = if k == m {
                p_calc[k] - y_kk.re * v_k * v_k
            } else {
                let y_km = ybus.entries[k * n + m];
                if y_km == Complex64::ZERO {
                    0.0
                } else {
                    let (sin_km, cos_km) = (v_ang[k] - v_ang[m]).sin_cos();
                    v_k * v_mag[m] * (-y_km.re * cos_km - y_km.im * sin_km)
                }
            };
        }

        // J4: dQ_k / d|V_m|
        for (col, &m) in v_buses.iter().enumerate() {
            jac[row_off + nt + col] = if k == m {
                q_calc[k] / v_k - y_kk.im * v_k
            } else {
                let y_km = ybus.entries[k * n + m];
                if y_km == Complex64::ZERO {
                    0.0
                } else {
                    let (sin_km, cos_km) = (v_ang[k] - v_ang[m]).sin_cos();
                    v_k * (y_km.re * sin_km - y_km.im * cos_km)
                }
            };
        }
    }

    jac
}

fn enforce_pv_q_limits(
    specs: &mut BusPowerSpecs,
    q_calc: &[f64],
    base_mva: f64,
    options: &PowerFlowOptions,
) -> bool {
    let q_margin_mvar = (options.tolerance_pu * base_mva).max(1e-9);
    let mut switched = false;

    for (k, &orig_kind) in specs.original_kinds.iter().enumerate() {
        if orig_kind != BusKind::Pv || specs.active_kinds[k] != BusKind::Pv || !specs.has_gen[k] {
            continue;
        }
        let q_gen_mvar = q_calc[k] * base_mva + specs.q_load_mvar[k];
        if q_gen_mvar > specs.q_max_mvar[k] + q_margin_mvar {
            specs.active_kinds[k] = BusKind::Pq;
            specs.q_spec_pu[k] = (specs.q_max_mvar[k] - specs.q_load_mvar[k]) / base_mva;
            switched = true;
        } else if q_gen_mvar < specs.q_min_mvar[k] - q_margin_mvar {
            specs.active_kinds[k] = BusKind::Pq;
            specs.q_spec_pu[k] = (specs.q_min_mvar[k] - specs.q_load_mvar[k]) / base_mva;
            switched = true;
        }
    }

    switched
}

fn build_power_flow_result(
    network: &PowerNetwork,
    ybus: &YBus,
    specs: &BusPowerSpecs,
    p_calc: &[f64],
    q_calc: &[f64],
    iterations: usize,
    max_mismatch_pu: f64,
) -> Result<PowerFlowResult, FlowError> {
    let base_mva = network.base_mva;
    let buses: Vec<BusResult> = ybus
        .bus_ids
        .iter()
        .enumerate()
        .map(|(idx, &bus_id)| BusResult {
            bus_id,
            v_mag_pu: specs.v_mag[idx],
            v_ang_rad: specs.v_ang[idx],
            p_net_mw: p_calc[idx] * base_mva,
            q_net_mvar: q_calc[idx] * base_mva,
        })
        .collect();

    let phasors: Vec<Complex64> = specs
        .v_mag
        .iter()
        .zip(specs.v_ang.iter())
        .map(|(&mag, &ang)| Complex64::from_polar(mag, ang))
        .collect();

    let mut branches = Vec::with_capacity(network.branches.len());
    let mut total_loss_mw = 0.0_f64;
    for branch in network.branches.values() {
        let flow = compute_branch_flow(branch, ybus, &phasors, base_mva)?;
        total_loss_mw += flow.p_loss_mw;
        branches.push(flow);
    }

    let slack_idx = specs.slack_idx;
    let slack_p_mw = p_calc[slack_idx] * base_mva + specs.p_load_mw[slack_idx];
    let slack_q_mvar = q_calc[slack_idx] * base_mva + specs.q_load_mvar[slack_idx];

    Ok(PowerFlowResult {
        converged: true,
        iterations,
        max_mismatch_pu,
        buses,
        branches,
        total_loss_mw,
        slack_p_mw,
        slack_q_mvar,
    })
}

fn compute_branch_flow(
    branch: &Branch,
    ybus: &YBus,
    phasors: &[Complex64],
    base_mva: f64,
) -> Result<BranchFlowResult, FlowError> {
    if !branch.in_service {
        return Ok(BranchFlowResult {
            branch_id: branch.id,
            p_from_mw: 0.0,
            q_from_mvar: 0.0,
            p_to_mw: 0.0,
            q_to_mvar: 0.0,
            s_max_mva: 0.0,
            loading_pct: 0.0,
            p_loss_mw: 0.0,
        });
    }

    let i = ybus
        .bus_index
        .get(&branch.from)
        .copied()
        .ok_or(ElectrError::BusNotFound(branch.from))?;
    let j = ybus
        .bus_index
        .get(&branch.to)
        .copied()
        .ok_or(ElectrError::BusNotFound(branch.to))?;
    let v_from = phasors[i];
    let v_to = phasors[j];

    let (i_from, i_to, rating_mva) = match &branch.kind {
        BranchKind::Line {
            r_pu,
            x_pu,
            b_charging_pu,
            rating_mva,
            ..
        } => {
            let (y_s, y_c) = line_pi_admittance(*r_pu, *x_pu, *b_charging_pu)?;
            (
                y_s * (v_from - v_to) + y_c * v_from,
                y_s * (v_to - v_from) + y_c * v_to,
                *rating_mva,
            )
        }
        BranchKind::Transformer {
            r_pu,
            x_pu,
            tap_ratio,
            phase_shift_rad,
            rating_mva,
            ..
        } => {
            let port = transformer_two_port(*r_pu, *x_pu, *tap_ratio, *phase_shift_rad)?;
            let i_f = port[0] * v_from + port[1] * v_to;
            let i_t = port[2] * v_from + port[3] * v_to;
            (i_f, i_t, *rating_mva)
        }
    };

    let s_from = v_from * i_from.conj();
    let s_to = v_to * i_to.conj();
    let p_from_mw = s_from.re * base_mva;
    let q_from_mvar = s_from.im * base_mva;
    let p_to_mw = s_to.re * base_mva;
    let q_to_mvar = s_to.im * base_mva;
    let s_max_mva = p_from_mw.hypot(q_from_mvar).max(p_to_mw.hypot(q_to_mvar));
    let loading_pct = if rating_mva > 0.0 {
        (s_max_mva / rating_mva) * 100.0
    } else {
        0.0
    };
    let p_loss_mw = p_from_mw + p_to_mw;

    Ok(BranchFlowResult {
        branch_id: branch.id,
        p_from_mw,
        q_from_mvar,
        p_to_mw,
        q_to_mvar,
        s_max_mva,
        loading_pct,
        p_loss_mw,
    })
}

fn upload_float_tensor<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>, FlowError> {
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&f32_data, shape, device)?)
        }
        other => Err(FlowError::UnsupportedDType(other)),
    }
}

fn download_float_vec<R: Runtime<DType = DType>>(
    tensor: &Tensor<R>,
    dtype: DType,
) -> Result<Vec<f64>, FlowError> {
    let contig = tensor.contiguous()?;
    match dtype {
        DType::F64 => Ok(contig.try_to_vec::<f64>()?),
        DType::F32 => {
            let vals = contig.try_to_vec::<f32>()?;
            Ok(vals.into_iter().map(f64::from).collect())
        }
        other => Err(FlowError::UnsupportedDType(other)),
    }
}

#[cfg(test)]
mod tests {
    use electr_core::{
        Branch, BranchId, BranchKind, Bus, BusId, BusKind, Complex64, ElectrError, Generator,
        GeneratorId, Load, LoadId, PowerNetwork,
    };
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    use super::{
        PowerFlowOptions, PowerFlowResult, assemble_jacobian, collect_unknown_buses,
        evaluate_injections, solve_newton_raphson,
    };
    use crate::error::FlowError;
    use crate::ybus::assemble_ybus;

    fn cpu_client() -> CpuClient {
        let device = CpuDevice::new();
        CpuRuntime::default_client(&device)
    }

    fn line_branch(
        id: u32,
        from: u32,
        to: u32,
        r_pu: f64,
        x_pu: f64,
        b_charging_pu: f64,
        rating_mva: f64,
    ) -> Branch {
        Branch {
            id: BranchId(id),
            from: BusId(from),
            to: BusId(to),
            kind: BranchKind::Line {
                r_pu,
                x_pu,
                b_charging_pu,
                r0_pu: r_pu * 2.5,
                x0_pu: x_pu * 2.5,
                rating_mva,
            },
            in_service: true,
        }
    }

    fn transformer_branch(
        id: u32,
        from: u32,
        to: u32,
        r_pu: f64,
        x_pu: f64,
        tap_ratio: f64,
        phase_shift_rad: f64,
    ) -> Branch {
        Branch {
            id: BranchId(id),
            from: BusId(from),
            to: BusId(to),
            kind: BranchKind::Transformer {
                r_pu,
                x_pu,
                r0_pu: r_pu,
                x0_pu: x_pu,
                tap_ratio,
                phase_shift_rad,
                rating_mva: 200.0,
                vector_group: "YNyn0".to_owned(),
            },
            in_service: true,
        }
    }

    fn assert_power_balance(net: &PowerNetwork, res: &PowerFlowResult, tol_mw: f64) {
        let slack_bus_id = net
            .buses
            .values()
            .find(|b| b.kind == BusKind::Slack)
            .map(|b| b.id);
        let non_slack_gen_mw: f64 = net
            .generators
            .values()
            .filter(|g| Some(g.bus) != slack_bus_id)
            .map(|g| g.p_mw)
            .sum();
        let total_gen_mw = res.slack_p_mw + non_slack_gen_mw;
        let total_load_mw: f64 = net
            .loads
            .values()
            .map(|l| l.p_mw * l.diversity_factor)
            .sum();
        let shunt_loss_mw: f64 = res
            .buses
            .iter()
            .filter_map(|br| {
                net.buses
                    .get(&br.bus_id)
                    .map(|b| br.v_mag_pu * br.v_mag_pu * b.shunt_g_pu * net.base_mva)
            })
            .sum();
        let residual = (total_gen_mw - (total_load_mw + res.total_loss_mw + shunt_loss_mw)).abs();
        assert!(
            residual < tol_mw,
            "power balance mismatch {residual:.3e} MW (gen={total_gen_mw}, \
             load={total_load_mw}, loss={})",
            res.total_loss_mw
        );
    }

    fn stagg_el_abiad_five_bus(pv_with_tap: bool) -> Result<PowerNetwork, FlowError> {
        let mut net = PowerNetwork::new("Stagg & El-Abiad 5-Bus", 100.0, 60.0);
        let mut b1 = Bus::new(BusId(1), "Bus 1", BusKind::Slack, 138.0);
        b1.v_mag_pu = 1.06;
        net.add_bus(b1)?;
        let b2_kind = if pv_with_tap {
            BusKind::Pv
        } else {
            BusKind::Pq
        };
        net.add_bus(Bus::new(BusId(2), "Bus 2", b2_kind, 138.0))?;
        net.add_bus(Bus::new(BusId(3), "Bus 3", BusKind::Pq, 138.0))?;
        net.add_bus(Bus::new(BusId(4), "Bus 4", BusKind::Pq, 138.0))?;
        net.add_bus(Bus::new(BusId(5), "Bus 5", BusKind::Pq, 138.0))?;

        net.add_branch(line_branch(1, 1, 2, 0.02, 0.06, 0.06, 200.0))?;
        net.add_branch(line_branch(2, 1, 3, 0.08, 0.24, 0.05, 200.0))?;
        net.add_branch(line_branch(3, 2, 3, 0.06, 0.18, 0.04, 200.0))?;
        net.add_branch(line_branch(4, 2, 4, 0.06, 0.18, 0.04, 200.0))?;
        net.add_branch(line_branch(5, 2, 5, 0.04, 0.12, 0.03, 200.0))?;
        if pv_with_tap {
            net.add_branch(transformer_branch(6, 3, 4, 0.01, 0.03, 1.025, 0.0))?;
        } else {
            net.add_branch(line_branch(6, 3, 4, 0.01, 0.03, 0.02, 200.0))?;
        }
        net.add_branch(line_branch(7, 4, 5, 0.08, 0.24, 0.05, 200.0))?;

        net.add_generator(Generator {
            id: GeneratorId(1),
            bus: BusId(2),
            p_mw: 40.0,
            q_mvar: 30.0,
            q_min_mvar: -40.0,
            q_max_mvar: 80.0,
            v_set_pu: 1.045,
            xd_subtransient_pu: 0.15,
            x2_pu: 0.15,
            x0_pu: 0.08,
            s_rated_mva: 100.0,
        })?;
        net.add_load(Load {
            id: LoadId(1),
            bus: BusId(2),
            p_mw: 20.0,
            q_mvar: 10.0,
            diversity_factor: 1.0,
        })?;
        net.add_load(Load {
            id: LoadId(2),
            bus: BusId(3),
            p_mw: 45.0,
            q_mvar: 15.0,
            diversity_factor: 1.0,
        })?;
        net.add_load(Load {
            id: LoadId(3),
            bus: BusId(4),
            p_mw: 40.0,
            q_mvar: 5.0,
            diversity_factor: 1.0,
        })?;
        net.add_load(Load {
            id: LoadId(4),
            bus: BusId(5),
            p_mw: 60.0,
            q_mvar: 10.0,
            diversity_factor: 1.0,
        })?;
        Ok(net)
    }

    fn three_bus_pv_tap_network(
        q_min_mvar: f64,
        q_max_mvar: f64,
    ) -> Result<PowerNetwork, FlowError> {
        let mut net = PowerNetwork::new("3-Bus PV + Phase-Shift Tap", 100.0, 50.0);
        let mut b1 = Bus::new(BusId(1), "Slack", BusKind::Slack, 110.0);
        b1.v_mag_pu = 1.05;
        net.add_bus(b1)?;
        net.add_bus(Bus::new(BusId(2), "Gen", BusKind::Pv, 110.0))?;
        net.add_bus(Bus::new(BusId(3), "Load", BusKind::Pq, 33.0))?;

        net.add_branch(line_branch(1, 1, 2, 0.02, 0.06, 0.04, 150.0))?;
        net.add_branch(line_branch(2, 1, 3, 0.03, 0.10, 0.03, 150.0))?;
        net.add_branch(transformer_branch(
            3,
            2,
            3,
            0.01,
            0.05,
            1.05,
            3.0_f64.to_radians(),
        ))?;

        net.add_generator(Generator {
            id: GeneratorId(1),
            bus: BusId(2),
            p_mw: 50.0,
            q_mvar: 0.0,
            q_min_mvar,
            q_max_mvar,
            v_set_pu: 1.02,
            xd_subtransient_pu: 0.12,
            x2_pu: 0.12,
            x0_pu: 0.06,
            s_rated_mva: 100.0,
        })?;
        net.add_load(Load {
            id: LoadId(1),
            bus: BusId(3),
            p_mw: 90.0,
            q_mvar: 30.0,
            diversity_factor: 1.0,
        })?;
        Ok(net)
    }

    #[test]
    fn two_bus_analytical_line_matches_closed_form() -> Result<(), FlowError> {
        let mut net = PowerNetwork::new("2-Bus Analytical", 100.0, 50.0);
        let e_pu = 1.05;
        let r_pu = 0.02;
        let x_pu = 0.08;
        let p_load_mw = 50.0;
        let q_load_mvar = 20.0;

        let mut b1 = Bus::new(BusId(1), "Slack", BusKind::Slack, 110.0);
        b1.v_mag_pu = e_pu;
        net.add_bus(b1)?;
        net.add_bus(Bus::new(BusId(2), "Load", BusKind::Pq, 110.0))?;
        net.add_branch(line_branch(1, 1, 2, r_pu, x_pu, 0.0, 100.0))?;
        net.add_load(Load {
            id: LoadId(1),
            bus: BusId(2),
            p_mw: p_load_mw,
            q_mvar: q_load_mvar,
            diversity_factor: 1.0,
        })?;

        let client = cpu_client();
        let res = solve_newton_raphson::<CpuRuntime>(
            &client,
            &net,
            DType::F64,
            &PowerFlowOptions {
                tolerance_pu: 1e-12,
                ..PowerFlowOptions::default()
            },
        )?;
        assert!(res.converged);
        assert!(res.max_mismatch_pu <= 1e-12);

        // Closed-form receiving-end phasor V2 = e + jf for zero-charging series line.
        let p_l = p_load_mw / net.base_mva;
        let q_l = q_load_mvar / net.base_mva;
        let a_term = p_l * r_pu + q_l * x_pu;
        let b_term = p_l * x_pu - q_l * r_pu;
        let f = -b_term / e_pu;
        let disc = e_pu * e_pu - 4.0 * (a_term + f * f);
        let e = 0.5 * (e_pu + disc.sqrt());
        let v2_exact = Complex64::new(e, f);
        let i_exact = (Complex64::new(e_pu, 0.0) - v2_exact) / Complex64::new(r_pu, x_pu);
        let s1_exact = Complex64::new(e_pu, 0.0) * i_exact.conj();
        let p_loss_exact_pu = i_exact.norm_sq() * r_pu;
        let q_loss_exact_pu = i_exact.norm_sq() * x_pu;

        let b2 = &res.buses[1];
        assert!((b2.v_mag_pu - v2_exact.mag()).abs() < 1e-11);
        assert!((b2.v_ang_rad - v2_exact.arg()).abs() < 1e-11);
        assert!((res.slack_p_mw / net.base_mva - s1_exact.re).abs() < 1e-11);
        assert!((res.slack_q_mvar / net.base_mva - s1_exact.im).abs() < 1e-11);

        let br = &res.branches[0];
        assert!((br.p_loss_mw / net.base_mva - p_loss_exact_pu).abs() < 1e-11);
        assert!(((br.q_from_mvar + br.q_to_mvar) / net.base_mva - q_loss_exact_pu).abs() < 1e-11);
        assert!((br.s_max_mva - s1_exact.mag() * net.base_mva).abs() < 1e-9);
        assert!((br.loading_pct - s1_exact.mag() * 100.0).abs() < 1e-9);
        assert_power_balance(&net, &res, 1e-10);
        Ok(())
    }

    #[test]
    fn stagg_el_abiad_five_bus_matches_published_reference() -> Result<(), FlowError> {
        let net = stagg_el_abiad_five_bus(false)?;
        let client = cpu_client();
        let res = solve_newton_raphson::<CpuRuntime>(
            &client,
            &net,
            DType::F64,
            &PowerFlowOptions::default(),
        )?;
        assert!(res.converged);

        let expected_v = [1.060000, 1.047438, 1.024175, 1.023566, 1.017937];
        let expected_deg = [0.0, -2.8064, -4.9970, -5.3291, -6.1503];
        for (bus, (&v_exp, &deg_exp)) in res
            .buses
            .iter()
            .zip(expected_v.iter().zip(expected_deg.iter()))
        {
            assert!(
                (bus.v_mag_pu - v_exp).abs() < 1e-5,
                "bus {} voltage {} != {}",
                bus.bus_id,
                bus.v_mag_pu,
                v_exp
            );
            assert!(
                (bus.v_ang_rad.to_degrees() - deg_exp).abs() < 1e-3,
                "bus {} angle {} deg != {} deg",
                bus.bus_id,
                bus.v_ang_rad.to_degrees(),
                deg_exp
            );
        }
        assert_power_balance(&net, &res, 1e-9);
        Ok(())
    }

    #[test]
    fn ieee_three_and_five_bus_pv_tap_transformer_power_balance() -> Result<(), FlowError> {
        let client = cpu_client();
        let opts = PowerFlowOptions {
            tolerance_pu: 1e-12,
            ..PowerFlowOptions::default()
        };

        let net3 = three_bus_pv_tap_network(-100.0, 100.0)?;
        let res3 = solve_newton_raphson::<CpuRuntime>(&client, &net3, DType::F64, &opts)?;
        assert!(res3.converged);
        assert!((res3.buses[1].v_mag_pu - 1.02).abs() < 1e-12);
        assert_power_balance(&net3, &res3, 1e-9);

        let net5 = stagg_el_abiad_five_bus(true)?;
        let res5 = solve_newton_raphson::<CpuRuntime>(&client, &net5, DType::F64, &opts)?;
        assert!(res5.converged);
        assert!((res5.buses[1].v_mag_pu - 1.045).abs() < 1e-12);
        assert_power_balance(&net5, &res5, 1e-9);
        Ok(())
    }

    #[test]
    fn jacobian_matches_central_finite_differences() -> Result<(), FlowError> {
        let mut net = three_bus_pv_tap_network(-100.0, 100.0)?;
        if let Some(b3) = net.buses.get_mut(&BusId(3)) {
            b3.shunt_g_pu = 0.02;
            b3.shunt_b_pu = -0.05;
        }
        let ybus = assemble_ybus(&net)?;
        let n = ybus.len();
        let kinds = [BusKind::Slack, BusKind::Pv, BusKind::Pq];
        let (theta_buses, v_buses) = collect_unknown_buses(&kinds);
        let nt = theta_buses.len();
        let dim = nt + v_buses.len();

        let v_mag = [1.05, 1.02, 0.96];
        let v_ang = [0.0, 0.04, -0.09];
        let mut p0 = vec![0.0; n];
        let mut q0 = vec![0.0; n];
        evaluate_injections(&ybus, &v_mag, &v_ang, &mut p0, &mut q0);
        let jac = assemble_jacobian(&ybus, &theta_buses, &v_buses, (&v_mag, &v_ang), &p0, &q0);

        let eps = 1e-7;
        for col in 0..dim {
            let mut mag_plus = v_mag;
            let mut mag_minus = v_mag;
            let mut ang_plus = v_ang;
            let mut ang_minus = v_ang;
            if col < nt {
                let idx = theta_buses[col];
                ang_plus[idx] += eps;
                ang_minus[idx] -= eps;
            } else {
                let idx = v_buses[col - nt];
                mag_plus[idx] += eps;
                mag_minus[idx] -= eps;
            }
            let (mut pp, mut qp, mut pm, mut qm) =
                (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
            evaluate_injections(&ybus, &mag_plus, &ang_plus, &mut pp, &mut qp);
            evaluate_injections(&ybus, &mag_minus, &ang_minus, &mut pm, &mut qm);

            for (r, &k) in theta_buses.iter().enumerate() {
                let fd = (pp[k] - pm[k]) / (2.0 * eps);
                assert!((jac[r * dim + col] - fd).abs() < 1e-7);
            }
            for (r, &k) in v_buses.iter().enumerate() {
                let fd = (qp[k] - qm[k]) / (2.0 * eps);
                assert!((jac[(nt + r) * dim + col] - fd).abs() < 1e-7);
            }
        }
        Ok(())
    }

    #[test]
    fn q_limit_enforcement_clamps_pv_bus_to_pq() -> Result<(), FlowError> {
        let client = cpu_client();
        // Unrestricted PV bus 2 absorbs ~80.35 Mvar; clamping q_min = -50 Mvar converts it to PQ.
        let net = three_bus_pv_tap_network(-50.0, 100.0)?;

        let unrestricted = solve_newton_raphson::<CpuRuntime>(
            &client,
            &net,
            DType::F64,
            &PowerFlowOptions {
                enforce_q_limits: false,
                ..PowerFlowOptions::default()
            },
        )?;
        assert!((unrestricted.buses[1].v_mag_pu - 1.02).abs() < 1e-12);
        assert!(unrestricted.buses[1].q_net_mvar < -70.0);

        let limited = solve_newton_raphson::<CpuRuntime>(
            &client,
            &net,
            DType::F64,
            &PowerFlowOptions {
                enforce_q_limits: true,
                ..PowerFlowOptions::default()
            },
        )?;
        assert!(limited.converged);
        assert!((limited.buses[1].q_net_mvar + 50.0).abs() < 1e-8);
        assert!(limited.buses[1].v_mag_pu > 1.02);
        assert_power_balance(&net, &limited, 1e-8);
        Ok(())
    }

    #[test]
    fn multi_dtype_f64_f32_and_rejects_i32() -> Result<(), FlowError> {
        let client = cpu_client();
        let net = stagg_el_abiad_five_bus(true)?;
        let opts = PowerFlowOptions {
            tolerance_pu: 1e-12,
            ..PowerFlowOptions::default()
        };

        let res64 = solve_newton_raphson::<CpuRuntime>(&client, &net, DType::F64, &opts)?;
        let res32 = solve_newton_raphson::<CpuRuntime>(&client, &net, DType::F32, &opts)?;
        assert!(res64.converged);
        assert!(res32.converged);
        for (b64, b32) in res64.buses.iter().zip(res32.buses.iter()) {
            assert!((b64.v_mag_pu - b32.v_mag_pu).abs() < 1e-6);
            assert!((b64.v_ang_rad - b32.v_ang_rad).abs() < 1e-6);
        }
        assert_power_balance(&net, &res32, 1e-6);

        let err = solve_newton_raphson::<CpuRuntime>(&client, &net, DType::I32, &opts);
        assert!(matches!(err, Err(FlowError::UnsupportedDType(DType::I32))));
        Ok(())
    }

    #[test]
    fn error_paths_and_single_slack_bus_handled_cleanly() -> Result<(), FlowError> {
        let client = cpu_client();
        let net = stagg_el_abiad_five_bus(false)?;

        let no_conv = solve_newton_raphson::<CpuRuntime>(
            &client,
            &net,
            DType::F64,
            &PowerFlowOptions {
                max_iterations: 1,
                tolerance_pu: 1e-12,
                enforce_q_limits: true,
            },
        );
        assert!(matches!(
            no_conv,
            Err(FlowError::DidNotConverge { iterations: 1, .. })
        ));

        let bad_tol = solve_newton_raphson::<CpuRuntime>(
            &client,
            &net,
            DType::F64,
            &PowerFlowOptions {
                tolerance_pu: 0.0,
                ..PowerFlowOptions::default()
            },
        );
        assert!(matches!(
            bad_tol,
            Err(FlowError::Core(ElectrError::InvalidParameter(_)))
        ));

        let mut single = PowerNetwork::new("Single Bus", 100.0, 50.0);
        single.add_bus(Bus::new(BusId(1), "Slack", BusKind::Slack, 11.0))?;
        single.add_load(Load {
            id: LoadId(1),
            bus: BusId(1),
            p_mw: 12.0,
            q_mvar: 4.0,
            diversity_factor: 1.0,
        })?;
        let single_res = solve_newton_raphson::<CpuRuntime>(
            &client,
            &single,
            DType::F64,
            &PowerFlowOptions::default(),
        )?;
        assert!(single_res.converged);
        assert_eq!(single_res.iterations, 0);
        assert!((single_res.slack_p_mw - 12.0).abs() < 1e-12);
        assert!((single_res.slack_q_mvar - 4.0).abs() < 1e-12);
        assert_power_balance(&single, &single_res, 1e-12);
        Ok(())
    }
}
