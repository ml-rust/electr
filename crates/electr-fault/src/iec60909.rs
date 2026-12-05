//! IEC 60909 symmetrical and asymmetrical short-circuit analysis via Fortescue components.

use electr_core::{BusId, Complex64, ElectrError, PowerNetwork};
use electr_flow::SequenceKind;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;

use crate::error::FaultError;
use crate::zbus::{SequenceZBus, build_sequence_zbus, validate_float_dtype};

/// Short-circuit fault topology selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FaultKind {
    /// Balanced three-phase short circuit (3-phase).
    ThreePhase,
    /// Single-line-to-ground fault on phase A through `fault_impedance_ohm`.
    SingleLineToGround,
    /// Line-to-line fault between phases B and C through `fault_impedance_ohm`.
    LineToLine,
    /// Double-line-to-ground fault on phases B and C to ground through `fault_impedance_ohm`.
    DoubleLineToGround,
}

/// IEC 60909 Table 1 equivalent voltage source factor `c` selector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VoltageFactorMode {
    /// Maximum short-circuit factor `c_max` (`1.10` per IEC 60909-0:2016 Table 1).
    Max,
    /// Minimum short-circuit factor `c_min` (`0.95` for `<= 1 kV`, `1.00` for `> 1 kV`).
    Min,
    /// User-specified positive voltage factor `c`.
    Custom(f64),
}

/// Options controlling IEC 60909 short-circuit evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaultOptions {
    /// IEC 60909 voltage factor `c` mode.
    pub voltage_factor: VoltageFactorMode,
    /// Fault impedance `Z_f` in ohms at the fault location (`0 + j0` for bolted faults).
    pub fault_impedance_ohm: Complex64,
    /// Floating-point `DType` used for `numr` linear algebra inversion (`F64` or `F32`).
    pub dtype: DType,
}

impl Default for FaultOptions {
    fn default() -> Self {
        Self {
            voltage_factor: VoltageFactorMode::Max,
            fault_impedance_ohm: Complex64::ZERO,
            dtype: DType::F64,
        }
    }
}

/// Short-circuit currents, Thevenin impedances, peak current, and post-fault bus voltages.
#[derive(Debug, Clone, PartialEq)]
pub struct FaultResult {
    /// Faulted bus identifier.
    pub bus_id: BusId,
    /// Simulated fault topology.
    pub fault_kind: FaultKind,
    /// IEC 60909 equivalent voltage factor `c` applied at the faulted bus.
    pub c_factor: f64,
    /// Positive-sequence Thevenin driving-point impedance `Z_1[k, k]` in per-unit.
    pub z1_pu: Complex64,
    /// Negative-sequence Thevenin driving-point impedance `Z_2[k, k]` in per-unit.
    pub z2_pu: Complex64,
    /// Zero-sequence Thevenin driving-point impedance `Z_0[k, k]` in per-unit.
    ///
    /// Non-finite (`inf + j*inf`) when the faulted bus lies in an ungrounded zero-sequence island.
    pub z0_pu: Complex64,
    /// Initial symmetrical short-circuit current `I''_k` in kA.
    pub i_k_double_prime_ka: f64,
    /// Peak short-circuit current `i_p = kappa * sqrt(2) * I''_k` in kA.
    pub i_p_ka: f64,
    /// Initial symmetrical short-circuit power `S''_k = sqrt(3) * U_n * I''_k` in MVA.
    pub s_k_double_prime_mva: f64,
    /// Equivalent fault-loop `R/X` ratio used in IEC 60909 `kappa`.
    pub r_over_x: f64,
    /// Fault phase current phasors `[I_a, I_b, I_c]` in kA.
    pub phase_currents_ka: [Complex64; 3],
    /// Post-fault phase voltages `[V_a, V_b, V_c]` in per-unit for every bus ordered by [`BusId`].
    pub post_fault_voltages_pu: Vec<(BusId, [Complex64; 3])>,
}

impl FaultResult {
    /// Returns the IEC 60909 peak factor `kappa` computed from `self.r_over_x`.
    #[must_use]
    pub fn kappa(&self) -> f64 {
        iec60909_kappa(self.r_over_x)
    }

    /// Computes the IEC 60909-0 thermal equivalent short-circuit current
    /// `I_th = I''_k * sqrt(m + n)` in kA for fault duration `duration_s` at `freq_hz`.
    ///
    /// Pass `ac_factor_n = 1.0` for far-from-generator faults (`I''_k = I_k`).
    pub fn thermal_equivalent_current_ka(
        &self,
        freq_hz: f64,
        duration_s: f64,
        ac_factor_n: f64,
    ) -> Result<f64, FaultError> {
        iec60909_thermal_current_ka(
            self.i_k_double_prime_ka,
            self.kappa(),
            freq_hz,
            duration_s,
            ac_factor_n,
        )
    }
}

/// Computes the IEC 60909-0 peak current factor `kappa = 1.02 + 0.98 * exp(-3 * R/X)`.
#[must_use]
pub fn iec60909_kappa(r_over_x: f64) -> f64 {
    1.02 + 0.98 * (-3.0 * r_over_x.max(0.0)).exp()
}

/// Computes the IEC 60909-0 DC component thermal factor `m` for peak factor `kappa`,
/// system frequency `freq_hz`, and fault duration `duration_s`.
///
/// Implements IEC 60909-0 Equation (100):
/// `m = (exp(4 * f * T_k * ln(kappa - 1)) - 1) / (2 * f * T_k * ln(kappa - 1))`.
pub fn iec60909_dc_thermal_factor(
    kappa: f64,
    freq_hz: f64,
    duration_s: f64,
) -> Result<f64, FaultError> {
    if !kappa.is_finite() || !(1.0..=2.0).contains(&kappa) {
        return Err(FaultError::InvalidFaultInput(format!(
            "IEC 60909 kappa must be finite and in [1.0, 2.0], got {kappa}"
        )));
    }
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(FaultError::InvalidFaultInput(format!(
            "freq_hz must be finite and positive, got {freq_hz}"
        )));
    }
    if !duration_s.is_finite() || duration_s <= 0.0 {
        return Err(FaultError::InvalidFaultInput(format!(
            "duration_s must be finite and positive, got {duration_s}"
        )));
    }
    if kappa <= 1.0 + 1e-12 {
        return Ok(0.0);
    }
    if (2.0 - kappa).abs() <= 1e-12 {
        return Ok(2.0);
    }
    let ln_km1 = (kappa - 1.0).ln();
    let denom = 2.0 * freq_hz * duration_s * ln_km1;
    Ok(((2.0 * denom).exp() - 1.0) / denom)
}

/// Computes the IEC 60909-0 thermal equivalent short-circuit current
/// `I_th = I''_k * sqrt(m + n)` in kA.
pub fn iec60909_thermal_current_ka(
    i_k_double_prime_ka: f64,
    kappa: f64,
    freq_hz: f64,
    duration_s: f64,
    ac_factor_n: f64,
) -> Result<f64, FaultError> {
    if !i_k_double_prime_ka.is_finite() || i_k_double_prime_ka < 0.0 {
        return Err(FaultError::InvalidFaultInput(format!(
            "i_k_double_prime_ka must be finite and non-negative, got {i_k_double_prime_ka}"
        )));
    }
    if !ac_factor_n.is_finite() || ac_factor_n < 0.0 {
        return Err(FaultError::InvalidFaultInput(format!(
            "ac_factor_n must be finite and non-negative, got {ac_factor_n}"
        )));
    }
    let m = iec60909_dc_thermal_factor(kappa, freq_hz, duration_s)?;
    Ok(i_k_double_prime_ka * (m + ac_factor_n).sqrt())
}

/// Resolves the IEC 60909 Table 1 equivalent voltage factor `c` for nominal line voltage `base_kv`.
pub fn iec60909_voltage_factor(base_kv: f64, mode: VoltageFactorMode) -> Result<f64, FaultError> {
    if !base_kv.is_finite() || base_kv <= 0.0 {
        return Err(ElectrError::InvalidParameter(format!(
            "bus base_kv must be finite and positive, got {base_kv}"
        ))
        .into());
    }
    match mode {
        VoltageFactorMode::Max => Ok(1.10),
        VoltageFactorMode::Min => Ok(if base_kv <= 1.0 { 0.95 } else { 1.00 }),
        VoltageFactorMode::Custom(c) => {
            if !c.is_finite() || c <= 0.0 {
                return Err(FaultError::InvalidFaultInput(format!(
                    "custom voltage factor c must be finite and positive, got {c}"
                )));
            }
            Ok(c)
        }
    }
}

/// Calculates an IEC 60909 short-circuit fault at `bus` using `client` and `opts`.
pub fn calculate_fault<R: Runtime<DType = DType>>(
    client: &R::Client,
    network: &PowerNetwork,
    bus: BusId,
    kind: FaultKind,
    opts: &FaultOptions,
) -> Result<FaultResult, FaultError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_fault_inputs::<R>(network, bus, opts)?;
    let zbus = build_sequence_zbus::<R>(client, network, opts.dtype)?;
    calculate_fault_from_zbus(network, &zbus, bus, kind, opts)
}

/// Evaluates an IEC 60909 short-circuit fault at `bus` reusing a precomputed [`SequenceZBus`].
pub fn calculate_fault_from_zbus(
    network: &PowerNetwork,
    zbus: &SequenceZBus,
    bus: BusId,
    kind: FaultKind,
    opts: &FaultOptions,
) -> Result<FaultResult, FaultError> {
    if !matches!(opts.dtype, DType::F64 | DType::F32) {
        return Err(FaultError::UnsupportedDType(opts.dtype));
    }
    validate_options_values(opts)?;

    let faulted_bus = network.bus(bus)?;
    let k = zbus
        .bus_index
        .get(&bus)
        .copied()
        .ok_or(ElectrError::BusNotFound(bus))?;
    if zbus.len() != network.buses.len() {
        return Err(FaultError::InvalidFaultInput(format!(
            "sequence Z-bus dimension {} does not match network bus count {}",
            zbus.len(),
            network.buses.len()
        )));
    }

    let c_factor = iec60909_voltage_factor(faulted_bus.base_kv, opts.voltage_factor)?;
    let z_f_pu = network.z_to_pu(opts.fault_impedance_ohm, faulted_bus.base_kv);
    let i_base_ka = network.i_base_ka(faulted_bus.base_kv);

    let z1_kk = zbus.driving_point(SequenceKind::Positive, bus)?;
    let z2_kk = zbus.driving_point(SequenceKind::Negative, bus)?;
    let z0_kk = zbus.driving_point(SequenceKind::Zero, bus)?;

    let (i0_pu, i1_pu, i2_pu, z_eq) =
        solve_sequence_fault_currents(bus, kind, c_factor, z1_kk, z2_kk, z0_kk, z_f_pu)?;

    let phase_pu = seq_to_phase(i0_pu, i1_pu, i2_pu);
    let phase_currents_ka = [
        phase_pu[0] * i_base_ka,
        phase_pu[1] * i_base_ka,
        phase_pu[2] * i_base_ka,
    ];
    let i_k_double_prime_ka = phase_currents_ka
        .iter()
        .fold(0.0_f64, |acc, &cur| acc.max(cur.mag()));

    let (r_over_x, i_p_ka) = compute_peak_current(i_k_double_prime_ka, z_eq);
    let s_k_double_prime_mva = 3.0_f64.sqrt() * faulted_bus.base_kv * i_k_double_prime_ka;
    let post_fault_voltages_pu =
        compute_post_fault_voltages(zbus, k, c_factor, i0_pu, i1_pu, i2_pu)?;

    Ok(FaultResult {
        bus_id: bus,
        fault_kind: kind,
        c_factor,
        z1_pu: z1_kk,
        z2_pu: z2_kk,
        z0_pu: z0_kk,
        i_k_double_prime_ka,
        i_p_ka,
        s_k_double_prime_mva,
        r_over_x,
        phase_currents_ka,
        post_fault_voltages_pu,
    })
}

/// Computes bolted or impedance three-phase faults across all network buses, reusing one
/// [`SequenceZBus`] build.
pub fn calculate_all_buses_3ph<R: Runtime<DType = DType>>(
    client: &R::Client,
    network: &PowerNetwork,
    opts: &FaultOptions,
) -> Result<Vec<FaultResult>, FaultError>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    validate_float_dtype::<R>(opts.dtype)?;
    validate_options_values(opts)?;
    let zbus = build_sequence_zbus::<R>(client, network, opts.dtype)?;

    let mut results = Vec::with_capacity(zbus.len());
    for &bus_id in &zbus.bus_ids {
        results.push(calculate_fault_from_zbus(
            network,
            &zbus,
            bus_id,
            FaultKind::ThreePhase,
            opts,
        )?);
    }
    Ok(results)
}

fn validate_fault_inputs<R: Runtime<DType = DType>>(
    network: &PowerNetwork,
    bus: BusId,
    opts: &FaultOptions,
) -> Result<(), FaultError> {
    validate_float_dtype::<R>(opts.dtype)?;
    validate_options_values(opts)?;
    let bus_ref = network.bus(bus)?;
    let _ = iec60909_voltage_factor(bus_ref.base_kv, opts.voltage_factor)?;
    Ok(())
}

fn validate_options_values(opts: &FaultOptions) -> Result<(), FaultError> {
    if let VoltageFactorMode::Custom(c) = opts.voltage_factor
        && (!c.is_finite() || c <= 0.0)
    {
        return Err(FaultError::InvalidFaultInput(format!(
            "custom voltage factor c must be finite and positive, got {c}"
        )));
    }
    if !opts.fault_impedance_ohm.is_finite() || opts.fault_impedance_ohm.re < 0.0 {
        return Err(FaultError::InvalidFaultInput(format!(
            "fault impedance must be finite with non-negative resistance, got {}",
            opts.fault_impedance_ohm
        )));
    }
    Ok(())
}

fn solve_sequence_fault_currents(
    bus: BusId,
    kind: FaultKind,
    c_factor: f64,
    z1: Complex64,
    z2: Complex64,
    z0: Complex64,
    z_f: Complex64,
) -> Result<(Complex64, Complex64, Complex64, Option<Complex64>), FaultError> {
    if !z1.is_finite() {
        return Err(FaultError::SingularImpedance(format!(
            "positive-sequence impedance at bus {bus} is non-finite"
        )));
    }
    let e_prefault = Complex64::new(c_factor, 0.0);

    match kind {
        FaultKind::ThreePhase => {
            let z_eq = z1 + z_f;
            let i1 = checked_complex_div(e_prefault, z_eq, "three-phase fault loop impedance")?;
            Ok((Complex64::ZERO, i1, Complex64::ZERO, Some(z_eq)))
        }
        FaultKind::SingleLineToGround => {
            ensure_finite_z2(bus, z2)?;
            if !z0.is_finite() {
                return Ok((Complex64::ZERO, Complex64::ZERO, Complex64::ZERO, None));
            }
            let z_eq = z1 + z2 + z0 + 3.0 * z_f;
            let i_seq = checked_complex_div(e_prefault, z_eq, "SLG fault loop impedance")?;
            Ok((i_seq, i_seq, i_seq, Some(z_eq)))
        }
        FaultKind::LineToLine => {
            ensure_finite_z2(bus, z2)?;
            let z_eq = z1 + z2 + z_f;
            let i1 = checked_complex_div(e_prefault, z_eq, "LL fault loop impedance")?;
            Ok((Complex64::ZERO, i1, -i1, Some(z_eq)))
        }
        FaultKind::DoubleLineToGround => {
            ensure_finite_z2(bus, z2)?;
            if !z0.is_finite() {
                // Without a zero-sequence return path, phases B and C cannot discharge to ground.
                let z_eq = z1 + z2;
                let i1 = checked_complex_div(e_prefault, z_eq, "ungrounded LLG loop impedance")?;
                return Ok((Complex64::ZERO, i1, -i1, Some(z_eq)));
            }
            let z0_branch = z0 + 3.0 * z_f;
            let denom_parallel = z2 + z0_branch;
            let z20 =
                checked_complex_div(z2 * z0_branch, denom_parallel, "LLG parallel impedance")?;
            let z_eq = z1 + z20;
            let i1 = checked_complex_div(e_prefault, z_eq, "LLG fault loop impedance")?;
            let i2 = -checked_complex_div(i1 * z0_branch, denom_parallel, "LLG negative-sequence")?;
            let i0 = -checked_complex_div(i1 * z2, denom_parallel, "LLG zero-sequence")?;
            Ok((i0, i1, i2, Some(z_eq)))
        }
    }
}

fn ensure_finite_z2(bus: BusId, z2: Complex64) -> Result<(), FaultError> {
    if !z2.is_finite() {
        return Err(FaultError::SingularImpedance(format!(
            "negative-sequence impedance at bus {bus} is ungrounded or open-circuit"
        )));
    }
    Ok(())
}

fn checked_complex_div(
    num: Complex64,
    den: Complex64,
    label: &str,
) -> Result<Complex64, FaultError> {
    if !den.is_finite() || den.re.abs().max(den.im.abs()) <= 0.0 {
        return Err(FaultError::SingularImpedance(format!(
            "{label} is zero or non-finite"
        )));
    }
    let result = num / den;
    if !result.is_finite() {
        return Err(FaultError::SingularImpedance(format!(
            "{label} overflowed f64 range"
        )));
    }
    Ok(result)
}

fn compute_peak_current(i_k_double_prime_ka: f64, z_eq: Option<Complex64>) -> (f64, f64) {
    let Some(z) = z_eq else {
        return (0.0, 0.0);
    };
    let r = z.re.max(0.0);
    let x = z.im.abs();
    let r_over_x = if x > 1e-15 {
        r / x
    } else if r > 0.0 {
        1e15
    } else {
        0.0
    };
    let kappa = iec60909_kappa(r_over_x);
    let i_p_ka = kappa * 2.0_f64.sqrt() * i_k_double_prime_ka;
    (r_over_x, i_p_ka)
}

fn compute_post_fault_voltages(
    zbus: &SequenceZBus,
    fault_idx: usize,
    c_factor: f64,
    i0_pu: Complex64,
    i1_pu: Complex64,
    i2_pu: Complex64,
) -> Result<Vec<(BusId, [Complex64; 3])>, FaultError> {
    let n = zbus.len();
    let e_pre = Complex64::new(c_factor, 0.0);
    let mut voltages = Vec::with_capacity(n);

    for (m, &bus_id) in zbus.bus_ids.iter().enumerate() {
        let z1_mk = zbus
            .get(SequenceKind::Positive, m, fault_idx)
            .ok_or_else(|| {
                FaultError::InvalidFaultInput("Z1 bus index out of bounds".to_owned())
            })?;
        let z2_mk = zbus
            .get(SequenceKind::Negative, m, fault_idx)
            .ok_or_else(|| {
                FaultError::InvalidFaultInput("Z2 bus index out of bounds".to_owned())
            })?;
        let z0_mk = zbus.get(SequenceKind::Zero, m, fault_idx).ok_or_else(|| {
            FaultError::InvalidFaultInput("Z0 bus index out of bounds".to_owned())
        })?;

        let v1 = e_pre - z1_mk * i1_pu;
        let v2 = if i2_pu == Complex64::ZERO || !z2_mk.is_finite() {
            Complex64::ZERO
        } else {
            -z2_mk * i2_pu
        };
        let v0 = if i0_pu == Complex64::ZERO || !z0_mk.is_finite() {
            Complex64::ZERO
        } else {
            -z0_mk * i0_pu
        };
        voltages.push((bus_id, seq_to_phase(v0, v1, v2)));
    }

    Ok(voltages)
}

fn seq_to_phase(seq0: Complex64, seq1: Complex64, seq2: Complex64) -> [Complex64; 3] {
    let a = Complex64::new(-0.5, 0.5 * 3.0_f64.sqrt());
    let a2 = a.conj();
    [
        seq0 + seq1 + seq2,
        seq0 + a2 * seq1 + a * seq2,
        seq0 + a * seq1 + a2 * seq2,
    ]
}

#[cfg(test)]
mod tests {
    use electr_core::{
        Branch, BranchId, BranchKind, Bus, BusId, BusKind, Complex64, ElectrError, Generator,
        GeneratorId, PowerNetwork,
    };
    use electr_flow::{SequenceKind, assemble_sequence_ybus};
    use numr::dtype::DType;
    use numr::runtime::Runtime;
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

    use super::{
        FaultKind, FaultOptions, VoltageFactorMode, calculate_all_buses_3ph, calculate_fault,
        iec60909_voltage_factor,
    };
    use crate::error::FaultError;
    use crate::zbus::build_sequence_zbus;

    fn cpu_client() -> CpuClient {
        let device = CpuDevice::new();
        CpuRuntime::default_client(&device)
    }

    fn make_generator(
        id: u32,
        bus: u32,
        xd_pu: f64,
        x2_pu: f64,
        x0_pu: f64,
        s_rated_mva: f64,
    ) -> Generator {
        Generator {
            id: GeneratorId(id),
            bus: BusId(bus),
            p_mw: 10.0,
            q_mvar: 0.0,
            q_min_mvar: -20.0,
            q_max_mvar: 20.0,
            v_set_pu: 1.0,
            xd_subtransient_pu: xd_pu,
            x2_pu,
            x0_pu,
            s_rated_mva,
        }
    }

    fn radial_source_and_line_network() -> Result<PowerNetwork, FaultError> {
        let mut net = PowerNetwork::new("Radial Source + Line", 100.0, 50.0);
        net.add_bus(Bus::new(BusId(1), "Source", BusKind::Slack, 11.0))?;
        net.add_bus(Bus::new(BusId(2), "Fault Bus", BusKind::Pq, 11.0))?;
        net.add_generator(make_generator(1, 1, 0.10, 0.12, 0.06, 100.0))?;
        net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Line {
                r_pu: 0.04,
                x_pu: 0.18,
                b_charging_pu: 0.0,
                r0_pu: 0.12,
                x0_pu: 0.54,
                rating_mva: 50.0,
            },
            in_service: true,
        })?;
        Ok(net)
    }

    fn three_bus_meshed_network() -> Result<PowerNetwork, FaultError> {
        let mut net = PowerNetwork::new("3-Bus Meshed Network", 100.0, 50.0);
        net.add_bus(Bus::new(BusId(1), "Gen 1", BusKind::Slack, 110.0))?;
        net.add_bus(Bus::new(BusId(2), "Gen 2", BusKind::Pv, 110.0))?;
        net.add_bus(Bus::new(BusId(3), "Load Bus", BusKind::Pq, 110.0))?;

        net.add_generator(make_generator(1, 1, 0.15, 0.15, 0.08, 100.0))?;
        net.add_generator(make_generator(2, 2, 0.20, 0.20, 0.10, 50.0))?;

        net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Line {
                r_pu: 0.02,
                x_pu: 0.08,
                b_charging_pu: 0.02,
                r0_pu: 0.06,
                x0_pu: 0.24,
                rating_mva: 120.0,
            },
            in_service: true,
        })?;
        net.add_branch(Branch {
            id: BranchId(2),
            from: BusId(1),
            to: BusId(3),
            kind: BranchKind::Line {
                r_pu: 0.03,
                x_pu: 0.12,
                b_charging_pu: 0.015,
                r0_pu: 0.09,
                x0_pu: 0.36,
                rating_mva: 100.0,
            },
            in_service: true,
        })?;
        net.add_branch(Branch {
            id: BranchId(3),
            from: BusId(2),
            to: BusId(3),
            kind: BranchKind::Line {
                r_pu: 0.025,
                x_pu: 0.10,
                b_charging_pu: 0.01,
                r0_pu: 0.075,
                x0_pu: 0.30,
                rating_mva: 100.0,
            },
            in_service: true,
        })?;

        Ok(net)
    }

    #[test]
    fn single_bus_and_radial_source_plus_line_exact_three_phase_and_kappa() -> Result<(), FaultError>
    {
        let client = cpu_client();

        // 1-bus radial source with machine-to-system MVA base conversion (50 MVA gen on 100 MVA base)
        let mut single_net = PowerNetwork::new("Single-Bus Radial Source", 100.0, 50.0);
        single_net.add_bus(Bus::new(BusId(1), "Source", BusKind::Slack, 11.0))?;
        single_net.add_generator(make_generator(1, 1, 0.12, 0.12, 0.06, 50.0))?;
        let single_opts = FaultOptions::default();
        let single_res = calculate_fault::<CpuRuntime>(
            &client,
            &single_net,
            BusId(1),
            FaultKind::ThreePhase,
            &single_opts,
        )?;
        // X1_sys = 0.12 * (100 / 50) = 0.24 pu -> |Z1_ohm| = 0.24 * (11^2 / 100)
        let z1_single_expected = Complex64::new(0.0, 0.24);
        assert!((single_res.z1_pu - z1_single_expected).mag() < 1e-12);
        let z1_single_ohm = single_net.z_to_ohm(z1_single_expected, 11.0);
        let ik_single_expected =
            single_res.c_factor * 11.0 / (3.0_f64.sqrt() * z1_single_ohm.mag());
        assert!((single_res.i_k_double_prime_ka - ik_single_expected).abs() < 1e-12);
        // Purely reactive loop: R/X = 0 -> kappa = 2.0
        assert!((single_res.r_over_x - 0.0).abs() < 1e-12);
        assert!((single_res.i_p_ka - 2.0 * 2.0_f64.sqrt() * ik_single_expected).abs() < 1e-12);

        let net = radial_source_and_line_network()?;
        let opts = FaultOptions {
            voltage_factor: VoltageFactorMode::Max,
            fault_impedance_ohm: Complex64::ZERO,
            dtype: DType::F64,
        };

        let res =
            calculate_fault::<CpuRuntime>(&client, &net, BusId(2), FaultKind::ThreePhase, &opts)?;
        assert_eq!(res.bus_id, BusId(2));
        assert_eq!(res.fault_kind, FaultKind::ThreePhase);
        assert!((res.c_factor - 1.10).abs() < 1e-12);

        // Analytical Thevenin impedance at Bus 2: Z1 = j0.10 + (0.04 + j0.18) = 0.04 + j0.28 pu
        let z1_expected_pu = Complex64::new(0.04, 0.28);
        assert!((res.z1_pu - z1_expected_pu).mag() < 1e-12);

        let u_n_kv = 11.0;
        let z1_expected_ohm = net.z_to_ohm(z1_expected_pu, u_n_kv);
        let ik_expected_ka = res.c_factor * u_n_kv / (3.0_f64.sqrt() * z1_expected_ohm.mag());
        let r_over_x_expected: f64 = 0.04 / 0.28;
        let kappa_expected = 1.02 + 0.98 * (-3.0 * r_over_x_expected).exp();
        let ip_expected_ka = kappa_expected * 2.0_f64.sqrt() * ik_expected_ka;
        let sk_expected_mva = 3.0_f64.sqrt() * u_n_kv * ik_expected_ka;

        assert!((res.i_k_double_prime_ka - ik_expected_ka).abs() < 1e-12);
        assert!((res.r_over_x - r_over_x_expected).abs() < 1e-12);
        assert!((res.i_p_ka - ip_expected_ka).abs() < 1e-12);
        assert!((res.s_k_double_prime_mva - sk_expected_mva).abs() < 1e-11);

        // Balanced phase currents of equal magnitude separated by 120 degrees
        assert!((res.phase_currents_ka[0].mag() - ik_expected_ka).abs() < 1e-12);
        assert!((res.phase_currents_ka[1].mag() - ik_expected_ka).abs() < 1e-12);
        assert!((res.phase_currents_ka[2].mag() - ik_expected_ka).abs() < 1e-12);
        let phase_sum =
            res.phase_currents_ka[0] + res.phase_currents_ka[1] + res.phase_currents_ka[2];
        assert!(phase_sum.mag() < 1e-12);

        // Bolted 3-phase fault collapses faulted bus voltage to zero
        let (_, v_faulted) = &res.post_fault_voltages_pu[1];
        for v_phase in v_faulted {
            assert!(v_phase.mag() < 1e-12);
        }

        // Source bus voltage drops only across line divider
        let (_, v_source) = &res.post_fault_voltages_pu[0];
        let v_src_expected = res.c_factor * (Complex64::new(0.04, 0.18) / z1_expected_pu);
        assert!((v_source[0] - v_src_expected).mag() < 1e-12);

        Ok(())
    }

    #[test]
    fn asymmetrical_faults_exact_fortescue_identities() -> Result<(), FaultError> {
        let client = cpu_client();
        let net = radial_source_and_line_network()?;
        let z_f_ohm = Complex64::new(0.25, 0.10);
        let opts = FaultOptions {
            voltage_factor: VoltageFactorMode::Min,
            fault_impedance_ohm: z_f_ohm,
            dtype: DType::F64,
        };

        // Nominal 11 kV (> 1 kV) gives c_min = 1.00
        assert!((iec60909_voltage_factor(11.0, VoltageFactorMode::Min)? - 1.00).abs() < 1e-12);
        assert!((iec60909_voltage_factor(0.4, VoltageFactorMode::Min)? - 0.95).abs() < 1e-12);
        assert!((iec60909_voltage_factor(0.4, VoltageFactorMode::Max)? - 1.10).abs() < 1e-12);

        let u_n_kv = 11.0;
        let i_base_ka = net.i_base_ka(u_n_kv);
        let z_f_pu = net.z_to_pu(z_f_ohm, u_n_kv);
        let z1_pu = Complex64::new(0.04, 0.28);
        let z2_pu = Complex64::new(0.04, 0.30);
        let z0_pu = Complex64::new(0.12, 0.60);

        // 1. Single-Line-to-Ground (SLG): Ib = Ic = 0, Ia = 3 * c * I_base / (Z1 + Z2 + Z0 + 3*Zf)
        let slg = calculate_fault::<CpuRuntime>(
            &client,
            &net,
            BusId(2),
            FaultKind::SingleLineToGround,
            &opts,
        )?;
        let ia_slg_expected = Complex64::new(3.0 * slg.c_factor * i_base_ka, 0.0)
            / (z1_pu + z2_pu + z0_pu + 3.0 * z_f_pu);
        assert!((slg.phase_currents_ka[0] - ia_slg_expected).mag() < 1e-12);
        assert!(slg.phase_currents_ka[1].mag() < 1e-12);
        assert!(slg.phase_currents_ka[2].mag() < 1e-12);
        assert!((slg.i_k_double_prime_ka - ia_slg_expected.mag()).abs() < 1e-12);

        // 2. Line-to-Line (LL) with equal Z1 == Z2 and bolted Zf = 0: Ia = 0, Ib = -Ic, |Ib| = sqrt(3)/2 * I_3ph
        let mut sym_net = radial_source_and_line_network()?;
        if let Some(g) = sym_net.generators.get_mut(&GeneratorId(1)) {
            g.x2_pu = g.xd_subtransient_pu;
        }
        let bolted_opts = FaultOptions {
            voltage_factor: VoltageFactorMode::Max,
            fault_impedance_ohm: Complex64::ZERO,
            dtype: DType::F64,
        };
        let f3 = calculate_fault::<CpuRuntime>(
            &client,
            &sym_net,
            BusId(2),
            FaultKind::ThreePhase,
            &bolted_opts,
        )?;
        let ll = calculate_fault::<CpuRuntime>(
            &client,
            &sym_net,
            BusId(2),
            FaultKind::LineToLine,
            &bolted_opts,
        )?;
        assert!(ll.phase_currents_ka[0].mag() < 1e-12);
        assert!((ll.phase_currents_ka[1] + ll.phase_currents_ka[2]).mag() < 1e-12);
        assert!(
            (ll.phase_currents_ka[1].mag() - 0.5 * 3.0_f64.sqrt() * f3.i_k_double_prime_ka).abs()
                < 1e-12
        );

        // 3. Double-Line-to-Ground (LLG): Ia = 0, Ib + Ic = I_g = 3 * I_0 * I_base, Vb = Vc = Z_f * I_g
        let llg = calculate_fault::<CpuRuntime>(
            &client,
            &net,
            BusId(2),
            FaultKind::DoubleLineToGround,
            &opts,
        )?;
        assert!(llg.phase_currents_ka[0].mag() < 1e-12);
        let z0_branch = z0_pu + 3.0 * z_f_pu;
        let z20 = (z2_pu * z0_branch) / (z2_pu + z0_branch);
        let i1_pu = Complex64::new(llg.c_factor, 0.0) / (z1_pu + z20);
        let i0_pu = -i1_pu * (z2_pu / (z2_pu + z0_branch));
        let ig_expected_ka = 3.0 * i0_pu * i_base_ka;
        let ig_actual_ka = llg.phase_currents_ka[1] + llg.phase_currents_ka[2];
        assert!((ig_actual_ka - ig_expected_ka).mag() < 1e-12);

        // Verify LLG phase boundary condition V_b == V_c == Z_f_pu * (I_b + I_c)_pu at faulted bus
        let (_, v_faulted_llg) = &llg.post_fault_voltages_pu[1];
        let v_ground_drop = z_f_pu * (3.0 * i0_pu);
        assert!((v_faulted_llg[1] - v_faulted_llg[2]).mag() < 1e-12);
        assert!((v_faulted_llg[1] - v_ground_drop).mag() < 1e-12);

        Ok(())
    }

    #[test]
    fn meshed_network_y1_times_z1_equals_identity_and_all_buses_3ph() -> Result<(), FaultError> {
        let client = cpu_client();
        let net = three_bus_meshed_network()?;

        let zbus = build_sequence_zbus::<CpuRuntime>(&client, &net, DType::F64)?;
        let n = zbus.len();
        assert_eq!(n, 3);
        assert!(!zbus.is_empty());

        // Reconstruct stamped Y1 (including generator admittances with machine-to-system MVA scaling)
        let mut y1_stamped = assemble_sequence_ybus(&net, SequenceKind::Positive)?;
        for generator in net.generators.values() {
            let idx = y1_stamped
                .bus_index
                .get(&generator.bus)
                .copied()
                .ok_or(ElectrError::BusNotFound(generator.bus))?;
            let scale = net.base_mva / generator.s_rated_mva;
            let y_gen = Complex64::new(0.0, generator.xd_subtransient_pu * scale).inv()?;
            y1_stamped.entries[idx * n + idx] += y_gen;
        }

        // Verify Y_1 * Z_1 == I_3 to < 1e-12
        for r in 0..n {
            for c in 0..n {
                let mut prod = Complex64::ZERO;
                for m in 0..n {
                    prod += y1_stamped.entries[r * n + m] * zbus.z1[m * n + c];
                }
                let expected = if r == c {
                    Complex64::ONE
                } else {
                    Complex64::ZERO
                };
                assert!(
                    (prod - expected).mag() < 1e-12,
                    "Y1*Z1[{r},{c}] = {prod}, expected {expected}"
                );
            }
        }

        // Verify calculate_all_buses_3ph matches single-bus calls and zeroes faulted bus voltage
        let opts = FaultOptions::default();
        let all_res = calculate_all_buses_3ph::<CpuRuntime>(&client, &net, &opts)?;
        assert_eq!(all_res.len(), 3);
        for (idx, res) in all_res.iter().enumerate() {
            let single = calculate_fault::<CpuRuntime>(
                &client,
                &net,
                res.bus_id,
                FaultKind::ThreePhase,
                &opts,
            )?;
            assert!((res.i_k_double_prime_ka - single.i_k_double_prime_ka).abs() < 1e-12);
            let (v_bus_id, v_phases) = &res.post_fault_voltages_pu[idx];
            assert_eq!(*v_bus_id, res.bus_id);
            for v in v_phases {
                assert!(v.mag() < 1e-12);
            }
        }

        Ok(())
    }

    #[test]
    fn isolated_zero_sequence_island_handles_3ph_and_slg_cleanly() -> Result<(), FaultError> {
        let client = cpu_client();
        let mut net = PowerNetwork::new("Dyn11 Isolated Zero Sequence", 100.0, 50.0);
        net.add_bus(Bus::new(BusId(1), "HV Delta Side", BusKind::Slack, 110.0))?;
        net.add_bus(Bus::new(BusId(2), "LV Grounded Side", BusKind::Pq, 11.0))?;
        net.add_generator(make_generator(1, 1, 0.12, 0.12, 0.0, 100.0))?;
        net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Transformer {
                r_pu: 0.01,
                x_pu: 0.08,
                r0_pu: 0.01,
                x0_pu: 0.08,
                tap_ratio: 1.0,
                phase_shift_rad: 0.0,
                rating_mva: 50.0,
                vector_group: "Dyn11".to_owned(),
            },
            in_service: true,
        })?;

        let zbus = build_sequence_zbus::<CpuRuntime>(&client, &net, DType::F64)?;
        let z0_hv = zbus.driving_point(SequenceKind::Zero, BusId(1))?;
        let z0_lv = zbus.driving_point(SequenceKind::Zero, BusId(2))?;
        assert!(!z0_hv.is_finite());
        assert!((z0_lv - Complex64::new(0.01, 0.08)).mag() < 1e-12);

        let opts = FaultOptions::default();
        // 3-phase fault on HV bus succeeds despite isolated Y0 island
        let hv_3ph =
            calculate_fault::<CpuRuntime>(&client, &net, BusId(1), FaultKind::ThreePhase, &opts)?;
        assert!(hv_3ph.i_k_double_prime_ka > 0.0);
        assert!(hv_3ph.i_k_double_prime_ka.is_finite());

        // SLG on isolated HV delta bus has zero ground-fault current
        let hv_slg = calculate_fault::<CpuRuntime>(
            &client,
            &net,
            BusId(1),
            FaultKind::SingleLineToGround,
            &opts,
        )?;
        assert_eq!(hv_slg.i_k_double_prime_ka, 0.0);
        assert_eq!(hv_slg.i_p_ka, 0.0);
        assert!(hv_slg.phase_currents_ka.iter().all(|c| c.mag() == 0.0));

        // LLG on isolated HV delta bus degenerates cleanly to LL current with zero NaN
        let hv_llg = calculate_fault::<CpuRuntime>(
            &client,
            &net,
            BusId(1),
            FaultKind::DoubleLineToGround,
            &opts,
        )?;
        let hv_ll =
            calculate_fault::<CpuRuntime>(&client, &net, BusId(1), FaultKind::LineToLine, &opts)?;
        assert!((hv_llg.i_k_double_prime_ka - hv_ll.i_k_double_prime_ka).abs() < 1e-12);
        assert!((hv_llg.phase_currents_ka[1] + hv_llg.phase_currents_ka[2]).mag() < 1e-12);

        // SLG on grounded Dyn11 LV bus yields positive current through transformer zero sequence
        let lv_slg = calculate_fault::<CpuRuntime>(
            &client,
            &net,
            BusId(2),
            FaultKind::SingleLineToGround,
            &opts,
        )?;
        assert!(lv_slg.i_k_double_prime_ka > 0.0);

        // Multi-bus ungrounded Y0 island (off-nominal tap YNyn0 + line with zero x0_pu)
        let mut island_net = PowerNetwork::new("Multi-bus Ungrounded Y0 Island", 100.0, 50.0);
        island_net.add_bus(Bus::new(BusId(1), "Bus 1", BusKind::Slack, 110.0))?;
        island_net.add_bus(Bus::new(BusId(2), "Bus 2", BusKind::Pq, 33.0))?;
        island_net.add_bus(Bus::new(BusId(3), "Bus 3", BusKind::Pq, 33.0))?;
        island_net.add_generator(make_generator(1, 1, 0.10, 0.10, 0.0, 0.0))?;
        island_net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Transformer {
                r_pu: 0.01,
                x_pu: 0.08,
                r0_pu: 0.01,
                x0_pu: 0.08,
                tap_ratio: 1.05,
                phase_shift_rad: 0.0,
                rating_mva: 50.0,
                vector_group: "YNyn0".to_owned(),
            },
            in_service: true,
        })?;
        island_net.add_branch(Branch {
            id: BranchId(2),
            from: BusId(2),
            to: BusId(3),
            kind: BranchKind::Line {
                r_pu: 0.02,
                x_pu: 0.06,
                b_charging_pu: 0.0,
                r0_pu: 0.06,
                x0_pu: 0.18,
                rating_mva: 40.0,
            },
            in_service: true,
        })?;
        let island_zbus = build_sequence_zbus::<CpuRuntime>(&client, &island_net, DType::F64)?;
        for bus_id in [BusId(1), BusId(2), BusId(3)] {
            assert!(
                !island_zbus
                    .driving_point(SequenceKind::Zero, bus_id)?
                    .is_finite()
            );
        }
        let island_3ph = calculate_fault::<CpuRuntime>(
            &client,
            &island_net,
            BusId(3),
            FaultKind::ThreePhase,
            &opts,
        )?;
        assert!(island_3ph.i_k_double_prime_ka > 0.0);

        Ok(())
    }

    #[test]
    fn multi_dtype_f64_f32_parity_and_rejects_i32_and_invalid_inputs() -> Result<(), FaultError> {
        let client = cpu_client();
        let net = three_bus_meshed_network()?;

        let opts_64 = FaultOptions {
            dtype: DType::F64,
            ..FaultOptions::default()
        };
        let opts_32 = FaultOptions {
            dtype: DType::F32,
            ..FaultOptions::default()
        };

        for kind in [
            FaultKind::ThreePhase,
            FaultKind::SingleLineToGround,
            FaultKind::LineToLine,
            FaultKind::DoubleLineToGround,
        ] {
            let r64 = calculate_fault::<CpuRuntime>(&client, &net, BusId(3), kind, &opts_64)?;
            let r32 = calculate_fault::<CpuRuntime>(&client, &net, BusId(3), kind, &opts_32)?;
            let rel_err =
                (r64.i_k_double_prime_ka - r32.i_k_double_prime_ka).abs() / r64.i_k_double_prime_ka;
            assert!(
                rel_err < 1e-5,
                "F32/F64 parity mismatch {rel_err:.3e} for {kind:?}"
            );
        }

        let bad_dtype = FaultOptions {
            dtype: DType::I32,
            ..FaultOptions::default()
        };
        assert!(matches!(
            build_sequence_zbus::<CpuRuntime>(&client, &net, DType::I32),
            Err(FaultError::UnsupportedDType(DType::I32))
        ));
        assert!(matches!(
            calculate_fault::<CpuRuntime>(
                &client,
                &net,
                BusId(3),
                FaultKind::ThreePhase,
                &bad_dtype
            ),
            Err(FaultError::UnsupportedDType(DType::I32))
        ));

        let bad_c = FaultOptions {
            voltage_factor: VoltageFactorMode::Custom(0.0),
            ..FaultOptions::default()
        };
        assert!(matches!(
            calculate_fault::<CpuRuntime>(&client, &net, BusId(1), FaultKind::ThreePhase, &bad_c),
            Err(FaultError::InvalidFaultInput(_))
        ));

        let bad_zf = FaultOptions {
            fault_impedance_ohm: Complex64::new(-0.1, 0.0),
            ..FaultOptions::default()
        };
        assert!(matches!(
            calculate_fault::<CpuRuntime>(&client, &net, BusId(1), FaultKind::ThreePhase, &bad_zf),
            Err(FaultError::InvalidFaultInput(_))
        ));

        assert!(matches!(
            calculate_fault::<CpuRuntime>(
                &client,
                &net,
                BusId(99),
                FaultKind::ThreePhase,
                &opts_64
            ),
            Err(FaultError::Core(ElectrError::BusNotFound(BusId(99))))
        ));

        // Network with no sources and no shunts produces singular positive-sequence admittance
        let mut no_source = PowerNetwork::new("No Source", 100.0, 50.0);
        no_source.add_bus(Bus::new(BusId(1), "Slack", BusKind::Slack, 11.0))?;
        no_source.add_bus(Bus::new(BusId(2), "Load", BusKind::Pq, 11.0))?;
        no_source.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Line {
                r_pu: 0.01,
                x_pu: 0.05,
                b_charging_pu: 0.0,
                r0_pu: 0.03,
                x0_pu: 0.15,
                rating_mva: 20.0,
            },
            in_service: true,
        })?;
        assert!(matches!(
            build_sequence_zbus::<CpuRuntime>(&client, &no_source, DType::F64),
            Err(FaultError::SingularImpedance(_))
        ));

        Ok(())
    }
}
