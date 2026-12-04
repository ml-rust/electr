//! Dense bus admittance matrix (`Y_bus`) assembly for positive, negative, and zero sequences.

use std::collections::BTreeMap;

use electr_core::{Branch, BranchKind, BusId, Complex64, ElectrError, PowerNetwork};

use crate::error::FlowError;

/// Symmetrical component sequence network selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SequenceKind {
    /// Positive-sequence network (1).
    Positive,
    /// Negative-sequence network (2).
    Negative,
    /// Zero-sequence network (0).
    Zero,
}

/// Dense row-major `n x n` bus admittance matrix (`Y_bus`) in per-unit.
#[derive(Debug, Clone, PartialEq)]
pub struct YBus {
    /// Ordered bus identifiers corresponding to matrix rows and columns `0..n`.
    pub bus_ids: Vec<BusId>,
    /// Mapping from [`BusId`] to dense matrix row/column index.
    pub bus_index: BTreeMap<BusId, usize>,
    /// Row-major `n x n` complex admittance entries in per-unit.
    pub entries: Vec<Complex64>,
}

impl YBus {
    /// Returns the matrix dimension `n` (number of buses).
    #[must_use]
    pub fn len(&self) -> usize {
        self.bus_ids.len()
    }

    /// Returns `true` when the admittance matrix has zero buses.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bus_ids.is_empty()
    }

    /// Returns the admittance entry `Y[row, col]` in per-unit, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> Option<Complex64> {
        let n = self.len();
        if row >= n || col >= n {
            return None;
        }
        self.entries.get(row * n + col).copied()
    }

    fn add_entry(&mut self, row: usize, col: usize, value: Complex64) {
        let n = self.len();
        if let Some(slot) = self.entries.get_mut(row * n + col) {
            *slot += value;
        }
    }
}

/// Assembles the positive-sequence per-unit bus admittance matrix `Y_bus` for `network`.
///
/// Validates network topology and parameters, then stamps nominal pi-section lines,
/// off-nominal tap and phase-shifting transformers, and bus static shunt admittances.
pub fn assemble_ybus(network: &PowerNetwork) -> Result<YBus, FlowError> {
    assemble_sequence_ybus(network, SequenceKind::Positive)
}

/// Assembles the per-unit bus admittance matrix for the requested symmetrical component
/// `sequence` (`Positive`, `Negative`, or `Zero`).
///
/// Passive lines and shunts share positive- and negative-sequence impedances, while
/// phase-shifting transformers conjugate their phase angle in negative sequence and apply
/// IEC 60076 vector-group grounding topology in zero sequence.
pub fn assemble_sequence_ybus(
    network: &PowerNetwork,
    sequence: SequenceKind,
) -> Result<YBus, FlowError> {
    network.validate()?;

    let n = network.buses.len();
    let mut bus_ids = Vec::with_capacity(n);
    let mut bus_index = BTreeMap::new();
    let mut entries = vec![Complex64::ZERO; n * n];

    for (idx, (&bus_id, bus)) in network.buses.iter().enumerate() {
        bus_ids.push(bus_id);
        bus_index.insert(bus_id, idx);
        if let Some(diag) = entries.get_mut(idx * n + idx) {
            *diag += Complex64::new(bus.shunt_g_pu, bus.shunt_b_pu);
        }
    }

    let mut ybus = YBus {
        bus_ids,
        bus_index,
        entries,
    };

    for branch in network.branches.values() {
        if branch.in_service {
            stamp_branch(&mut ybus, branch, sequence)?;
        }
    }

    Ok(ybus)
}

pub(crate) fn line_pi_admittance(
    r_pu: f64,
    x_pu: f64,
    b_charging_pu: f64,
) -> Result<(Complex64, Complex64), FlowError> {
    let y_series = Complex64::new(r_pu, x_pu).inv()?;
    let y_shunt_half = Complex64::new(0.0, 0.5 * b_charging_pu);
    Ok((y_series, y_shunt_half))
}

/// Computes the 2-port transformer admittance entries `[y_ii, y_ij, y_ji, y_jj]` in per-unit
/// for `a = tap_ratio * e^{j * phase_shift_rad}` on the `from` winding.
pub(crate) fn transformer_two_port(
    r_pu: f64,
    x_pu: f64,
    tap_ratio: f64,
    phase_shift_rad: f64,
) -> Result<[Complex64; 4], FlowError> {
    let y = Complex64::new(r_pu, x_pu).inv()?;
    let a = Complex64::from_polar(tap_ratio, phase_shift_rad);
    let a_norm_sq = a.norm_sq();
    if !a_norm_sq.is_finite() || a_norm_sq <= 0.0 {
        return Err(ElectrError::InvalidParameter(
            "transformer tap ratio squared must be finite and positive".to_owned(),
        )
        .into());
    }
    let y_ii = y / a_norm_sq;
    let y_ij = -y.checked_div(a.conj())?;
    let y_ji = -y.checked_div(a)?;
    Ok([y_ii, y_ij, y_ji, y])
}

fn stamp_branch(ybus: &mut YBus, branch: &Branch, sequence: SequenceKind) -> Result<(), FlowError> {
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

    match &branch.kind {
        BranchKind::Line {
            r_pu,
            x_pu,
            b_charging_pu,
            r0_pu,
            x0_pu,
            ..
        } => {
            let (r, x, b_c) = match sequence {
                SequenceKind::Positive | SequenceKind::Negative => (*r_pu, *x_pu, *b_charging_pu),
                SequenceKind::Zero => (*r0_pu, *x0_pu, 0.0),
            };
            let (y_s, y_c) = line_pi_admittance(r, x, b_c)?;
            ybus.add_entry(i, i, y_s + y_c);
            ybus.add_entry(j, j, y_s + y_c);
            ybus.add_entry(i, j, -y_s);
            ybus.add_entry(j, i, -y_s);
        }
        BranchKind::Transformer {
            r_pu,
            x_pu,
            r0_pu,
            x0_pu,
            tap_ratio,
            phase_shift_rad,
            vector_group,
            ..
        } => match sequence {
            SequenceKind::Positive => {
                let port = transformer_two_port(*r_pu, *x_pu, *tap_ratio, *phase_shift_rad)?;
                stamp_two_port(ybus, i, j, port);
            }
            SequenceKind::Negative => {
                let port = transformer_two_port(*r_pu, *x_pu, *tap_ratio, -*phase_shift_rad)?;
                stamp_two_port(ybus, i, j, port);
            }
            SequenceKind::Zero => {
                stamp_zero_sequence_transformer(
                    ybus,
                    i,
                    j,
                    *r0_pu,
                    *x0_pu,
                    *tap_ratio,
                    vector_group,
                )?;
            }
        },
    }

    Ok(())
}

fn stamp_two_port(ybus: &mut YBus, i: usize, j: usize, port: [Complex64; 4]) {
    ybus.add_entry(i, i, port[0]);
    ybus.add_entry(i, j, port[1]);
    ybus.add_entry(j, i, port[2]);
    ybus.add_entry(j, j, port[3]);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WindingConnection {
    GroundedWye,
    UngroundedWye,
    Delta,
}

fn stamp_zero_sequence_transformer(
    ybus: &mut YBus,
    i: usize,
    j: usize,
    r0_pu: f64,
    x0_pu: f64,
    tap_ratio: f64,
    vector_group: &str,
) -> Result<(), FlowError> {
    let (primary, secondary) = parse_vector_group(vector_group)?;
    match (primary, secondary) {
        (WindingConnection::GroundedWye, WindingConnection::GroundedWye) => {
            let port = transformer_two_port(r0_pu, x0_pu, tap_ratio, 0.0)?;
            stamp_two_port(ybus, i, j, port);
        }
        (WindingConnection::GroundedWye, WindingConnection::Delta) => {
            let y0 = Complex64::new(r0_pu, x0_pu).inv()?;
            ybus.add_entry(i, i, y0 / (tap_ratio * tap_ratio));
        }
        (WindingConnection::Delta, WindingConnection::GroundedWye) => {
            let y0 = Complex64::new(r0_pu, x0_pu).inv()?;
            ybus.add_entry(j, j, y0);
        }
        _ => {}
    }
    Ok(())
}

fn parse_vector_group(raw: &str) -> Result<(WindingConnection, WindingConnection), FlowError> {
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

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_6;

    use electr_core::{
        Branch, BranchId, BranchKind, Bus, BusId, BusKind, Complex64, ElectrError, PowerNetwork,
    };

    use super::{SequenceKind, assemble_sequence_ybus, assemble_ybus};
    use crate::error::FlowError;

    fn assert_complex_close(actual: Complex64, expected: Complex64, tol: f64) {
        assert!(
            (actual - expected).mag() < tol,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn line_pi_model_and_bus_shunt_stamps() -> Result<(), FlowError> {
        let mut net = PowerNetwork::new("Two-Bus Line", 100.0, 50.0);
        let mut b1 = Bus::new(BusId(1), "Slack", BusKind::Slack, 138.0);
        b1.shunt_g_pu = 0.01;
        b1.shunt_b_pu = 0.05;
        let b2 = Bus::new(BusId(2), "Load", BusKind::Pq, 138.0);
        net.add_bus(b1)?;
        net.add_bus(b2)?;
        net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Line {
                r_pu: 0.02,
                x_pu: 0.06,
                b_charging_pu: 0.04,
                r0_pu: 0.05,
                x0_pu: 0.15,
                rating_mva: 100.0,
            },
            in_service: true,
        })?;

        let ybus = assemble_ybus(&net)?;
        assert_eq!(ybus.len(), 2);
        assert!(!ybus.is_empty());
        assert!(ybus.get(2, 0).is_none());

        let y_s = Complex64::new(0.02, 0.06).inv()?;
        let y_c = Complex64::new(0.0, 0.02);
        let y_shunt = Complex64::new(0.01, 0.05);

        let y00 = ybus.get(0, 0).ok_or(ElectrError::BusNotFound(BusId(1)))?;
        let y01 = ybus.get(0, 1).ok_or(ElectrError::BusNotFound(BusId(2)))?;
        let y10 = ybus.get(1, 0).ok_or(ElectrError::BusNotFound(BusId(1)))?;
        let y11 = ybus.get(1, 1).ok_or(ElectrError::BusNotFound(BusId(2)))?;

        assert_complex_close(y00, y_s + y_c + y_shunt, 1e-12);
        assert_complex_close(y11, y_s + y_c, 1e-12);
        assert_complex_close(y01, -y_s, 1e-12);
        assert_complex_close(y10, -y_s, 1e-12);
        Ok(())
    }

    #[test]
    fn phase_shifting_tap_transformer_and_sequence_networks() -> Result<(), FlowError> {
        let mut net = PowerNetwork::new("Transformer Sequences", 100.0, 50.0);
        net.add_bus(Bus::new(BusId(1), "HV", BusKind::Slack, 110.0))?;
        net.add_bus(Bus::new(BusId(2), "LV", BusKind::Pq, 11.0))?;
        net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Transformer {
                r_pu: 0.01,
                x_pu: 0.08,
                r0_pu: 0.02,
                x0_pu: 0.10,
                tap_ratio: 1.05,
                phase_shift_rad: FRAC_PI_6,
                rating_mva: 50.0,
                vector_group: "Dyn11".to_owned(),
            },
            in_service: true,
        })?;

        let y1 = assemble_sequence_ybus(&net, SequenceKind::Positive)?;
        let y2 = assemble_sequence_ybus(&net, SequenceKind::Negative)?;
        let y0 = assemble_sequence_ybus(&net, SequenceKind::Zero)?;

        let y = Complex64::new(0.01, 0.08).inv()?;
        let a = Complex64::from_polar(1.05, FRAC_PI_6);
        assert_complex_close(y1.entries[0], y / a.norm_sq(), 1e-12);
        assert_complex_close(y1.entries[1], -(y / a.conj()), 1e-12);
        assert_complex_close(y1.entries[2], -(y / a), 1e-12);
        assert_complex_close(y1.entries[3], y, 1e-12);
        assert!((y1.entries[1] - y1.entries[2]).mag() > 1.0);

        // Negative sequence reverses transformer phase shift.
        assert_complex_close(y2.entries[1], -(y / a), 1e-12);
        assert_complex_close(y2.entries[2], -(y / a.conj()), 1e-12);

        // Dyn11 isolates HV delta and grounds LV wye.
        let y0_xfmr = Complex64::new(0.02, 0.10).inv()?;
        assert_complex_close(y0.entries[0], Complex64::ZERO, 1e-12);
        assert_complex_close(y0.entries[1], Complex64::ZERO, 1e-12);
        assert_complex_close(y0.entries[2], Complex64::ZERO, 1e-12);
        assert_complex_close(y0.entries[3], y0_xfmr, 1e-12);

        Ok(())
    }
}
