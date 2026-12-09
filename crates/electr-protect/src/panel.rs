//! Distribution panel phase balancing: greedy Longest Processing Time (LPT) assignment of
//! single-phase circuits to phases L1, L2, and L3, with per-phase demand and current.

use serde::{Deserialize, Serialize};

use crate::error::{ProtectError, check_positive};

/// Maximum phase current at or below which the panel is treated as unloaded, in amperes (`A`).
const UNLOADED_CURRENT_A: f64 = 1.0e-12;

/// One circuit of a distribution panel as seen by phase balancing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelCircuitLoad {
    /// Circuit identifier. Breaks ties between equal demands in the LPT ordering.
    pub id: String,
    /// Connected apparent power in volt-amperes (`VA`). Must be finite and non-negative.
    pub load_va: f64,
    /// Demand factor, dimensionless, in `[0, 1]`. Demand is `load_va * demand_factor`.
    pub demand_factor: f64,
    /// `true` for a balanced three-phase circuit (one third of its demand on each phase);
    /// `false` for a single-phase circuit that the balancer assigns to one phase.
    pub three_phase: bool,
}

/// Phase carrying a circuit after balancing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PanelPhase {
    /// Single-phase circuit assigned to phase L1.
    L1,
    /// Single-phase circuit assigned to phase L2.
    L2,
    /// Single-phase circuit assigned to phase L3.
    L3,
    /// Balanced three-phase circuit spread equally over L1, L2, and L3.
    ThreePhase,
}

/// Result of balancing a panel's circuits across phases L1, L2, and L3.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhaseBalance {
    /// Phase of each circuit, in the same order as the input slice.
    pub assignments: Vec<PanelPhase>,
    /// Demand apparent power per phase `[L1, L2, L3]` in volt-amperes (`VA`).
    pub phase_va: [f64; 3],
    /// Demand current per phase `[L1, L2, L3]` in amperes (`A`), `VA / V_LN`.
    pub phase_current_a: [f64; 3],
    /// Current imbalance in percent, `(I_max - I_min) / I_max * 100`; `0.0` when unloaded
    /// (`I_max` at or below 1e-12 A).
    ///
    /// This is a max-min spread relative to the maximum phase current. It is NOT the NEMA
    /// MG 1 (max deviation from the average) or IEC 60034-1 / IEC 61000 (negative-sequence
    /// over positive-sequence) unbalance definition, and values are not comparable with them.
    pub imbalance_pct: f64,
}

/// Balances panel circuits across phases L1, L2, and L3 with greedy LPT scheduling.
///
/// Algorithm:
/// 1. Demand `D = load_va * demand_factor` in `VA` for each circuit.
/// 2. Each three-phase circuit adds `D / 3` to every phase.
/// 3. Single-phase circuits are sorted by `D` descending; ties break by `id` (ascending),
///    then by input index.
/// 4. Each single-phase circuit in that order goes to the currently lightest phase
///    (lowest index wins an exact tie).
/// 5. `V_LN = line_to_line_v / sqrt(3)` and phase current `I = VA / V_LN`.
///
/// The input is not modified; assignments are returned in input order. An empty slice is
/// valid and returns zero VA, zero current, 0 % imbalance, and no assignments.
///
/// # Errors
///
/// Returns [`ProtectError::InvalidInput`] when `line_to_line_v` (V) is non-finite or not
/// positive, when any `load_va` is non-finite or negative, or when any `demand_factor`
/// is non-finite or outside `[0, 1]`.
pub fn balance_panel_phases(
    circuits: &[PanelCircuitLoad],
    line_to_line_v: f64,
) -> Result<PhaseBalance, ProtectError> {
    check_positive(line_to_line_v, "line_to_line_v")?;
    let demands = validated_demands(circuits)?;

    let mut totals_va = [0.0_f64; 3];
    let mut assignments = vec![PanelPhase::ThreePhase; circuits.len()];
    let mut single_phase: Vec<(usize, f64, &str)> = Vec::new();
    for (idx, (circuit, &demand_va)) in circuits.iter().zip(&demands).enumerate() {
        if circuit.three_phase {
            let third = demand_va / 3.0;
            for total in &mut totals_va {
                *total += third;
            }
        } else {
            single_phase.push((idx, demand_va, circuit.id.as_str()));
        }
    }

    single_phase.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.2.cmp(b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    for (idx, demand_va, _) in single_phase {
        let mut lightest = 0_usize;
        if totals_va[1] < totals_va[lightest] {
            lightest = 1;
        }
        if totals_va[2] < totals_va[lightest] {
            lightest = 2;
        }
        totals_va[lightest] += demand_va;
        if let Some(slot) = assignments.get_mut(idx) {
            *slot = match lightest {
                0 => PanelPhase::L1,
                1 => PanelPhase::L2,
                _ => PanelPhase::L3,
            };
        }
    }

    let v_ln = line_to_line_v / 3.0_f64.sqrt();
    let phase_current_a = totals_va.map(|va| va / v_ln);
    let max_a = phase_current_a.iter().copied().fold(f64::MIN, f64::max);
    let min_a = phase_current_a.iter().copied().fold(f64::MAX, f64::min);
    let imbalance_pct = if max_a > UNLOADED_CURRENT_A {
        (max_a - min_a) / max_a * 100.0
    } else {
        0.0
    };

    Ok(PhaseBalance {
        assignments,
        phase_va: totals_va,
        phase_current_a,
        imbalance_pct,
    })
}

/// Validates every circuit and returns its demand in volt-amperes (`VA`), in input order.
fn validated_demands(circuits: &[PanelCircuitLoad]) -> Result<Vec<f64>, ProtectError> {
    circuits
        .iter()
        .map(|c| {
            if !c.load_va.is_finite() || c.load_va < 0.0 {
                return Err(ProtectError::InvalidInput(format!(
                    "circuit '{}' load_va must be finite and non-negative, got {}",
                    c.id, c.load_va
                )));
            }
            if !c.demand_factor.is_finite() || !(0.0..=1.0).contains(&c.demand_factor) {
                return Err(ProtectError::InvalidInput(format!(
                    "circuit '{}' demand_factor must be in [0, 1], got {}",
                    c.id, c.demand_factor
                )));
            }
            Ok(c.load_va * c.demand_factor)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{PanelCircuitLoad, PanelPhase, balance_panel_phases};
    use crate::error::ProtectError;

    const TOL: f64 = 1e-9;

    fn circuit(id: &str, load_va: f64, demand_factor: f64, three_phase: bool) -> PanelCircuitLoad {
        PanelCircuitLoad {
            id: id.to_owned(),
            load_va,
            demand_factor,
            three_phase,
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < TOL
    }

    #[test]
    fn three_single_phase_circuits_balance_to_hand_values() -> Result<(), ProtectError> {
        // LPT order 1800, 1785, 1650 -> L1, L2, L3.
        let circuits = [
            circuit("C1", 1800.0, 1.0, false),
            circuit("C2", 1650.0, 1.0, false),
            circuit("C3", 2100.0, 0.85, false),
        ];
        let r = balance_panel_phases(&circuits, 400.0)?;
        assert!(close(r.phase_va[0], 1800.0));
        assert!(close(r.phase_va[1], 1785.0));
        assert!(close(r.phase_va[2], 1650.0));
        assert_eq!(
            r.assignments,
            vec![PanelPhase::L1, PanelPhase::L3, PanelPhase::L2]
        );
        assert!(close(r.imbalance_pct, 150.0 / 1800.0 * 100.0));
        Ok(())
    }

    #[test]
    fn three_phase_plus_six_single_phase_matches_lpt_trace() -> Result<(), ProtectError> {
        // Base 5100 each. LPT: 3230->L1 (8330), 3060->L2 (8160), 2890->L3 (7990),
        // 2400->L3 (10390), 2200->L2 (10360), 2100->L1 (10430).
        let circuits = [
            circuit("S2100", 2100.0, 1.0, false),
            circuit("P3", 15300.0, 1.0, true),
            circuit("S3230", 3230.0, 1.0, false),
            circuit("S2200", 2200.0, 1.0, false),
            circuit("S3060", 3060.0, 1.0, false),
            circuit("S2400", 2400.0, 1.0, false),
            circuit("S2890", 2890.0, 1.0, false),
        ];
        let r = balance_panel_phases(&circuits, 415.0)?;
        assert!(close(r.phase_va[0], 10430.0));
        assert!(close(r.phase_va[1], 10360.0));
        assert!(close(r.phase_va[2], 10390.0));
        let v_ln = 415.0 / 3.0_f64.sqrt();
        assert!(close(r.phase_current_a[0], 10430.0 / v_ln));
        assert!(close(r.phase_current_a[1], 10360.0 / v_ln));
        assert!(close(r.phase_current_a[2], 10390.0 / v_ln));
        assert!(close(
            r.imbalance_pct,
            (10430.0 - 10360.0) / 10430.0 * 100.0
        ));
        assert_eq!(
            r.assignments,
            vec![
                PanelPhase::L1,
                PanelPhase::ThreePhase,
                PanelPhase::L1,
                PanelPhase::L2,
                PanelPhase::L2,
                PanelPhase::L3,
                PanelPhase::L3,
            ]
        );
        Ok(())
    }

    #[test]
    fn equal_demands_are_ordered_by_id_then_index() -> Result<(), ProtectError> {
        let circuits = [
            circuit("b", 1000.0, 1.0, false),
            circuit("a", 1000.0, 1.0, false),
            circuit("c", 1000.0, 1.0, false),
        ];
        let r = balance_panel_phases(&circuits, 400.0)?;
        assert_eq!(
            r.assignments,
            vec![PanelPhase::L2, PanelPhase::L1, PanelPhase::L3]
        );

        let dup = [
            circuit("x", 500.0, 1.0, false),
            circuit("x", 500.0, 1.0, false),
        ];
        let r = balance_panel_phases(&dup, 400.0)?;
        assert_eq!(r.assignments, vec![PanelPhase::L1, PanelPhase::L2]);
        Ok(())
    }

    #[test]
    fn empty_list_returns_zeros() -> Result<(), ProtectError> {
        let r = balance_panel_phases(&[], 400.0)?;
        assert!(r.assignments.is_empty());
        assert_eq!(r.phase_va, [0.0; 3]);
        assert_eq!(r.phase_current_a, [0.0; 3]);
        assert_eq!(r.imbalance_pct, 0.0);
        Ok(())
    }

    #[test]
    fn does_not_mutate_input() -> Result<(), ProtectError> {
        let circuits = vec![circuit("a", 100.0, 0.5, false)];
        let before = circuits.clone();
        balance_panel_phases(&circuits, 400.0)?;
        assert_eq!(circuits, before);
        Ok(())
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let ok = circuit("ok", 100.0, 1.0, false);
        let bad_loads = [f64::NAN, f64::INFINITY, -1.0];
        for load in bad_loads {
            let r = balance_panel_phases(&[circuit("x", load, 1.0, false)], 400.0);
            assert!(
                matches!(r, Err(ProtectError::InvalidInput(_))),
                "load {load}"
            );
        }
        let bad_factors = [f64::NAN, f64::INFINITY, -0.1, 1.0001];
        for factor in bad_factors {
            let r = balance_panel_phases(&[circuit("x", 100.0, factor, true)], 400.0);
            assert!(
                matches!(r, Err(ProtectError::InvalidInput(_))),
                "factor {factor}"
            );
        }
        let bad_volts = [f64::NAN, f64::INFINITY, 0.0, -400.0];
        for volts in bad_volts {
            let r = balance_panel_phases(std::slice::from_ref(&ok), volts);
            assert!(matches!(r, Err(ProtectError::InvalidInput(_))), "V {volts}");
        }
    }

    #[test]
    fn demand_factor_bounds_are_inclusive() -> Result<(), ProtectError> {
        let r = balance_panel_phases(
            &[
                circuit("z", 100.0, 0.0, false),
                circuit("f", 100.0, 1.0, false),
            ],
            400.0,
        )?;
        assert!(close(r.phase_va[0], 100.0));
        Ok(())
    }
}
