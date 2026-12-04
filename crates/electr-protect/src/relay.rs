//! IEC 60255-151 / IEEE C37.112 inverse-time overcurrent relay curves and grading coordination.

use serde::{Deserialize, Serialize};

use crate::error::{ProtectError, check_non_negative, check_positive};

/// Inverse definite minimum time (IDMT) overcurrent relay characteristic curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RelayCurve {
    /// IEC 60255-151 Standard Inverse (`k = 0.14`, `alpha = 0.02`).
    IecStandardInverse,
    /// IEC 60255-151 Very Inverse (`k = 13.5`, `alpha = 1.0`).
    IecVeryInverse,
    /// IEC 60255-151 Extremely Inverse (`k = 80.0`, `alpha = 2.0`).
    IecExtremelyInverse,
    /// IEC 60255-151 Long-Time Inverse (`k = 120.0`, `alpha = 1.0`).
    IecLongTimeInverse,
    /// IEEE C37.112 Moderately Inverse (`A = 0.0515`, `B = 0.1140`, `p = 0.02`).
    IeeeModeratelyInverse,
    /// IEEE C37.112 Very Inverse (`A = 19.61`, `B = 0.491`, `p = 2.0`).
    IeeeVeryInverse,
    /// IEEE C37.112 Extremely Inverse (`A = 28.2`, `B = 0.1217`, `p = 2.0`).
    IeeeExtremelyInverse,
    /// Custom IEC-form inverse curve `t = TMS * k / (M^alpha - 1)`.
    CustomIec {
        /// Curve scale constant `k > 0`.
        k: f64,
        /// Current-multiple exponent `alpha > 0`.
        alpha: f64,
    },
}

impl RelayCurve {
    /// Validates curve constants for custom curve definitions.
    pub fn validate(&self) -> Result<(), ProtectError> {
        if let Self::CustomIec { k, alpha } = *self {
            check_positive(k, "CustomIec k")?;
            check_positive(alpha, "CustomIec alpha")?;
        }
        Ok(())
    }

    /// Evaluates the unit-multiplier (`TMS = 1.0` / `TD = 1.0`) operating time in s for `psm > 1.0`.
    #[must_use]
    pub fn base_time_s(&self, psm: f64) -> Option<f64> {
        if !psm.is_finite() || psm <= 1.0 || self.validate().is_err() {
            return None;
        }
        let t = match *self {
            Self::IecStandardInverse => iec_base(0.14, 0.02, psm)?,
            Self::IecVeryInverse => iec_base(13.5, 1.0, psm)?,
            Self::IecExtremelyInverse => iec_base(80.0, 2.0, psm)?,
            Self::IecLongTimeInverse => iec_base(120.0, 1.0, psm)?,
            Self::IeeeModeratelyInverse => ieee_base(0.0515, 0.1140, 0.02, psm)?,
            Self::IeeeVeryInverse => ieee_base(19.61, 0.491, 2.0, psm)?,
            Self::IeeeExtremelyInverse => ieee_base(28.2, 0.1217, 2.0, psm)?,
            Self::CustomIec { k, alpha } => iec_base(k, alpha, psm)?,
        };
        if t.is_finite() && t > 0.0 {
            Some(t)
        } else {
            None
        }
    }
}

fn iec_base(k: f64, alpha: f64, psm: f64) -> Option<f64> {
    let denom = psm.powf(alpha) - 1.0;
    if !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    Some(k / denom)
}

fn ieee_base(a: f64, b: f64, p: f64, psm: f64) -> Option<f64> {
    let denom = psm.powf(p) - 1.0;
    if !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    Some(a / denom + b)
}

/// Overcurrent protection relay pickup, IDMT curve, and optional instantaneous high-set settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelaySetting {
    /// Relay identifier or protection zone tag.
    pub id: String,
    /// Inverse-time characteristic curve.
    pub curve: RelayCurve,
    /// IDMT phase pickup current `I_s` in A (`> 0`).
    pub pickup_a: f64,
    /// Time multiplier (`TMS` for IEC curves, `TD` for IEEE curves; `> 0`).
    pub time_multiplier: f64,
    /// Optional instantaneous high-set pickup `I>>` in A (`> pickup_a`).
    #[serde(default)]
    pub instantaneous_a: Option<f64>,
    /// Intentional delay of the instantaneous element in s (`>= 0`).
    #[serde(default)]
    pub instantaneous_delay_s: f64,
}

impl RelaySetting {
    /// Validates all relay pickup, multiplier, curve, and instantaneous parameters.
    pub fn validate(&self) -> Result<(), ProtectError> {
        if self.id.trim().is_empty() {
            return Err(ProtectError::InvalidInput(
                "relay id must not be empty".to_owned(),
            ));
        }
        self.curve.validate()?;
        check_positive(self.pickup_a, "pickup_a")?;
        check_positive(self.time_multiplier, "time_multiplier")?;
        check_non_negative(self.instantaneous_delay_s, "instantaneous_delay_s")?;
        if let Some(i_inst) = self.instantaneous_a {
            check_positive(i_inst, "instantaneous_a")?;
            if i_inst <= self.pickup_a {
                return Err(ProtectError::InvalidInput(format!(
                    "relay '{}' instantaneous_a ({i_inst}) must exceed pickup_a ({})",
                    self.id, self.pickup_a
                )));
            }
        }
        Ok(())
    }
}

/// Computes the relay trip time in seconds for `fault_current_a`.
///
/// Returns `None` when `fault_current_a <= setting.pickup_a` or when the setting or current is invalid.
/// When `fault_current_a` exceeds `instantaneous_a`, the trip time is capped by `instantaneous_delay_s`.
#[must_use]
pub fn trip_time_s(setting: &RelaySetting, fault_current_a: f64) -> Option<f64> {
    if setting.validate().is_err()
        || !fault_current_a.is_finite()
        || fault_current_a <= setting.pickup_a
    {
        return None;
    }
    let psm = fault_current_a / setting.pickup_a;
    let base_t = setting.curve.base_time_s(psm)?;
    let idmt_t = setting.time_multiplier * base_t;
    if !idmt_t.is_finite() {
        return None;
    }
    if let Some(i_inst) = setting.instantaneous_a
        && fault_current_a > i_inst
    {
        return Some(idmt_t.min(setting.instantaneous_delay_s));
    }
    Some(idmt_t)
}

/// Downstream/upstream relay pair and required minimum coordination time interval (CTI).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinationPair {
    /// Downstream relay closest to the faulted feeder.
    pub downstream: RelaySetting,
    /// Upstream backup relay on the source side.
    pub upstream: RelaySetting,
    /// Minimum required grading margin `t_upstream - t_downstream` in s (`>= 0`).
    pub min_cti_s: f64,
}

/// Per-current relay trip-time and grading margin details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinationPoint {
    /// Evaluated prospective fault current in A.
    pub fault_current_a: f64,
    /// Downstream relay trip time in s.
    pub t_downstream_s: f64,
    /// Upstream relay trip time in s.
    pub t_upstream_s: f64,
    /// Observed grading margin `t_upstream_s - t_downstream_s` in s.
    pub margin_s: f64,
    /// Whether `margin_s >= min_cti_s` at this fault current.
    pub passed: bool,
}

/// Aggregate coordination audit across one or more fault currents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoordinationReport {
    /// Downstream relay identifier.
    pub downstream_id: String,
    /// Upstream relay identifier.
    pub upstream_id: String,
    /// Required minimum CTI in s.
    pub min_cti_s: f64,
    /// Minimum grading margin observed across all evaluated fault currents in s.
    pub min_margin_s: f64,
    /// Fault current at which `min_margin_s` occurred in A.
    pub worst_case_current_a: f64,
    /// `true` if every evaluated fault current meets `margin_s >= min_cti_s`.
    pub coordinated: bool,
    /// Detailed per-current operating times and margins.
    pub points: Vec<CoordinationPoint>,
}

impl CoordinationReport {
    /// Returns `Ok(())` when coordinated, or [`ProtectError::CoordinationViolation`] otherwise.
    pub fn ensure_coordinated(&self) -> Result<(), ProtectError> {
        if !self.coordinated {
            return Err(ProtectError::CoordinationViolation(format!(
                "upstream '{}' vs downstream '{}': min margin {:.4} s at {:.1} A < CTI {:.4} s",
                self.upstream_id,
                self.downstream_id,
                self.min_margin_s,
                self.worst_case_current_a,
                self.min_cti_s
            )));
        }
        Ok(())
    }
}

/// Checks `t_upstream - t_downstream >= pair.min_cti_s` across every current in `test_currents_a`.
pub fn check_coordination(
    pair: &CoordinationPair,
    test_currents_a: &[f64],
) -> Result<CoordinationReport, ProtectError> {
    pair.downstream.validate()?;
    pair.upstream.validate()?;
    check_non_negative(pair.min_cti_s, "min_cti_s")?;

    if test_currents_a.is_empty() {
        return Err(ProtectError::InvalidInput(
            "test_currents_a must not be empty".to_owned(),
        ));
    }

    let mut points = Vec::with_capacity(test_currents_a.len());
    let mut min_margin_s = f64::INFINITY;
    let mut worst_case_current_a = 0.0;

    for &current in test_currents_a {
        check_positive(current, "test_current_a")?;
        let t_down_opt = trip_time_s(&pair.downstream, current);
        let t_up_opt = trip_time_s(&pair.upstream, current);

        let (t_down, t_up) = match (t_down_opt, t_up_opt) {
            (Some(td), Some(tu)) => (td, tu),
            (Some(_), None) => {
                return Err(ProtectError::CoordinationViolation(format!(
                    "upstream '{}' does not pick up at {current:.1} A while downstream '{}' trips",
                    pair.upstream.id, pair.downstream.id
                )));
            }
            (None, Some(_)) => {
                return Err(ProtectError::CoordinationViolation(format!(
                    "upstream '{}' trips at {current:.1} A while downstream '{}' does not pick up",
                    pair.upstream.id, pair.downstream.id
                )));
            }
            (None, None) => {
                return Err(ProtectError::InvalidInput(format!(
                    "test current {current:.1} A does not exceed pickup of '{}' or '{}'",
                    pair.downstream.id, pair.upstream.id
                )));
            }
        };

        let margin_s = t_up - t_down;
        let passed = margin_s >= pair.min_cti_s;
        if margin_s < min_margin_s {
            min_margin_s = margin_s;
            worst_case_current_a = current;
        }
        points.push(CoordinationPoint {
            fault_current_a: current,
            t_downstream_s: t_down,
            t_upstream_s: t_up,
            margin_s,
            passed,
        });
    }

    Ok(CoordinationReport {
        downstream_id: pair.downstream.id.clone(),
        upstream_id: pair.upstream.id.clone(),
        min_cti_s: pair.min_cti_s,
        min_margin_s,
        worst_case_current_a,
        coordinated: min_margin_s >= pair.min_cti_s,
        points,
    })
}

/// Solves the exact minimum upstream `TMS` / `TD` required to achieve `min_cti_s` above
/// `downstream` at `max_fault_a`.
pub fn solve_upstream_tms(
    downstream: &RelaySetting,
    upstream_template: &RelaySetting,
    max_fault_a: f64,
    min_cti_s: f64,
) -> Result<f64, ProtectError> {
    downstream.validate()?;
    upstream_template.validate()?;
    check_positive(max_fault_a, "max_fault_a")?;
    check_non_negative(min_cti_s, "min_cti_s")?;

    let t_down = trip_time_s(downstream, max_fault_a).ok_or_else(|| {
        ProtectError::CoordinationViolation(format!(
            "downstream '{}' does not pick up at max_fault_a={max_fault_a:.1} A",
            downstream.id
        ))
    })?;

    let target_t_up = t_down + min_cti_s;
    let psm_up = max_fault_a / upstream_template.pickup_a;
    let base_up = upstream_template.curve.base_time_s(psm_up).ok_or_else(|| {
        ProtectError::CoordinationViolation(format!(
            "upstream '{}' does not pick up at max_fault_a={max_fault_a:.1} A",
            upstream_template.id
        ))
    })?;

    if let Some(i_inst) = upstream_template.instantaneous_a
        && max_fault_a > i_inst
        && upstream_template.instantaneous_delay_s < target_t_up
    {
        return Err(ProtectError::CoordinationViolation(format!(
            "upstream '{}' instantaneous delay ({:.3} s) at {:.1} A is below required {:.3} s",
            upstream_template.id, upstream_template.instantaneous_delay_s, max_fault_a, target_t_up
        )));
    }

    let mut tms = target_t_up / base_up;
    if !tms.is_finite() || tms <= 0.0 {
        return Err(ProtectError::CoordinationViolation(
            "computed upstream TMS is non-positive or non-finite".to_owned(),
        ));
    }

    // Compensate for at most a few ULPs of floating-point division rounding so roundtrip
    // evaluation `tms * base_up - t_down >= min_cti_s` holds strictly in IEEE 754 `f64`.
    let mut guard = 0_u8;
    while tms * base_up - t_down < min_cti_s && guard < 8 {
        tms = tms.next_up();
        guard += 1;
    }

    Ok(tms)
}

/// JSON-serializable protection scheme pack holding relay settings and coordination pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RelayPack {
    /// Protection pack identifier.
    pub name: String,
    /// Relay configurations included in this pack.
    pub relays: Vec<RelaySetting>,
    /// Upstream/downstream grading pairs.
    #[serde(default)]
    pub pairs: Vec<CoordinationPair>,
}

impl RelayPack {
    /// Parses and validates a JSON protection relay pack.
    pub fn from_json_str(json: &str) -> Result<Self, ProtectError> {
        let pack: Self = serde_json::from_str(json)?;
        pack.validate()?;
        Ok(pack)
    }

    /// Serializes this relay pack to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, ProtectError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Validates all relay settings and coordination pairs in the pack.
    pub fn validate(&self) -> Result<(), ProtectError> {
        for relay in &self.relays {
            relay.validate()?;
        }
        for pair in &self.pairs {
            pair.downstream.validate()?;
            pair.upstream.validate()?;
            check_non_negative(pair.min_cti_s, "min_cti_s")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CoordinationPair, RelayCurve, RelayPack, RelaySetting, check_coordination,
        solve_upstream_tms, trip_time_s,
    };
    use crate::error::ProtectError;

    fn make_relay(id: &str, curve: RelayCurve, pickup_a: f64, tms: f64) -> RelaySetting {
        RelaySetting {
            id: id.to_owned(),
            curve,
            pickup_a,
            time_multiplier: tms,
            instantaneous_a: None,
            instantaneous_delay_s: 0.0,
        }
    }

    #[test]
    fn iec_and_ieee_curves_exact_analytical_trip_times() -> Result<(), ProtectError> {
        // Non-trip at or below pickup
        let iec_si = make_relay("R-SI", RelayCurve::IecStandardInverse, 100.0, 1.0);
        assert_eq!(trip_time_s(&iec_si, 50.0), None);
        assert_eq!(trip_time_s(&iec_si, 100.0), None);

        // IEC Standard Inverse at PSM = 10, TMS = 1.0: 0.14 / (10^0.02 - 1)
        let t_si = trip_time_s(&iec_si, 1000.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected trip time".to_owned()))?;
        let expected_si = 0.14 / (10.0_f64.powf(0.02) - 1.0);
        assert!((t_si - expected_si).abs() < 1e-12);
        assert!((t_si - 2.970_598_6).abs() < 1e-6);

        // IEC Very Inverse at PSM = 10, TMS = 0.5: 0.5 * 13.5 / (10 - 1) = 0.75 s
        let iec_vi = make_relay("R-VI", RelayCurve::IecVeryInverse, 100.0, 0.5);
        let t_vi = trip_time_s(&iec_vi, 1000.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected VI trip".to_owned()))?;
        assert!((t_vi - 0.75).abs() < 1e-12);

        // IEC Extremely Inverse at PSM = 5, TMS = 1.0: 80.0 / (25 - 1) = 10/3 s
        let iec_ei = make_relay("R-EI", RelayCurve::IecExtremelyInverse, 100.0, 1.0);
        let t_ei = trip_time_s(&iec_ei, 500.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected EI trip".to_owned()))?;
        assert!((t_ei - (80.0 / 24.0)).abs() < 1e-12);

        // IEC Long-Time Inverse at PSM = 5, TMS = 0.2: 0.2 * 120.0 / 4.0 = 6.0 s
        let iec_lti = make_relay("R-LTI", RelayCurve::IecLongTimeInverse, 100.0, 0.2);
        let t_lti = trip_time_s(&iec_lti, 500.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected LTI trip".to_owned()))?;
        assert!((t_lti - 6.0).abs() < 1e-12);

        // IEEE Moderately Inverse at PSM = 10, TD = 1.0
        let ieee_mi = make_relay("R-MI", RelayCurve::IeeeModeratelyInverse, 100.0, 1.0);
        let t_mi = trip_time_s(&ieee_mi, 1000.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected IEEE MI trip".to_owned()))?;
        let expected_mi = 0.0515 / (10.0_f64.powf(0.02) - 1.0) + 0.1140;
        assert!((t_mi - expected_mi).abs() < 1e-12);

        // IEEE Very Inverse at PSM = 5, TD = 2.0
        let ieee_vi = make_relay("R-IEEE-VI", RelayCurve::IeeeVeryInverse, 100.0, 2.0);
        let t_ieee_vi = trip_time_s(&ieee_vi, 500.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected IEEE VI trip".to_owned()))?;
        let expected_ieee_vi = 2.0 * (19.61 / 24.0 + 0.491);
        assert!((t_ieee_vi - expected_ieee_vi).abs() < 1e-12);

        // IEEE Extremely Inverse at PSM = 5, TD = 1.5
        let ieee_ei = make_relay("R-IEEE-EI", RelayCurve::IeeeExtremelyInverse, 100.0, 1.5);
        let t_ieee_ei = trip_time_s(&ieee_ei, 500.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected IEEE EI trip".to_owned()))?;
        let expected_ieee_ei = 1.5 * (28.2 / 24.0 + 0.1217);
        assert!((t_ieee_ei - expected_ieee_ei).abs() < 1e-12);

        // Instantaneous high-set caps trip time above I>>
        let mut with_inst = iec_si;
        with_inst.instantaneous_a = Some(2000.0);
        with_inst.instantaneous_delay_s = 0.02;
        let t_below_inst = trip_time_s(&with_inst, 1500.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected IDMT trip".to_owned()))?;
        assert!(t_below_inst > 2.0);
        let t_above_inst = trip_time_s(&with_inst, 2500.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected inst trip".to_owned()))?;
        assert!((t_above_inst - 0.02).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn coordination_margin_pass_fail_and_solve_upstream_tms_roundtrip() -> Result<(), ProtectError>
    {
        let downstream = make_relay("R-FEEDER", RelayCurve::IecStandardInverse, 200.0, 0.15);
        let upstream_bad = make_relay("R-INCOMER", RelayCurve::IecStandardInverse, 400.0, 0.15);
        let test_currents = [600.0, 1200.0, 3000.0, 6000.0];
        let min_cti_s = 0.30;

        // Fail case: upstream TMS too low, report shows negative or insufficient margin
        let bad_pair = CoordinationPair {
            downstream: downstream.clone(),
            upstream: upstream_bad.clone(),
            min_cti_s,
        };
        let bad_report = check_coordination(&bad_pair, &test_currents)?;
        assert!(!bad_report.coordinated);
        assert!(bad_report.min_margin_s < min_cti_s);
        assert!((bad_report.worst_case_current_a - 6000.0).abs() < 1e-12);
        assert!(matches!(
            bad_report.ensure_coordinated(),
            Err(ProtectError::CoordinationViolation(_))
        ));

        // Solve exact minimum upstream TMS at max fault current (6000 A)
        let solved_tms = solve_upstream_tms(&downstream, &upstream_bad, 6000.0, min_cti_s)?;
        let mut upstream_good = upstream_bad;
        upstream_good.time_multiplier = solved_tms;

        // Roundtrip check across all test currents passes with exact CTI at 6000 A
        let good_pair = CoordinationPair {
            downstream,
            upstream: upstream_good.clone(),
            min_cti_s,
        };
        let good_report = check_coordination(&good_pair, &test_currents)?;
        assert!(good_report.coordinated);
        good_report.ensure_coordinated()?;
        assert!((good_report.min_margin_s - min_cti_s).abs() < 1e-11);
        assert!((good_report.worst_case_current_a - 6000.0).abs() < 1e-12);

        // Instantaneous element on upstream below required target time rejects solve
        upstream_good.instantaneous_a = Some(5000.0);
        upstream_good.instantaneous_delay_s = 0.02;
        assert!(matches!(
            solve_upstream_tms(&good_pair.downstream, &upstream_good, 6000.0, min_cti_s),
            Err(ProtectError::CoordinationViolation(_))
        ));

        Ok(())
    }

    #[test]
    fn relay_pack_json_roundtrip() -> Result<(), ProtectError> {
        let pack = RelayPack {
            name: "Substation-MV-Pack".to_owned(),
            relays: vec![
                make_relay("R1", RelayCurve::IecStandardInverse, 150.0, 0.2),
                make_relay("R2", RelayCurve::IeeeVeryInverse, 300.0, 0.5),
            ],
            pairs: vec![CoordinationPair {
                downstream: make_relay("R1", RelayCurve::IecStandardInverse, 150.0, 0.2),
                upstream: make_relay("R2", RelayCurve::IecStandardInverse, 300.0, 0.55),
                min_cti_s: 0.3,
            }],
        };
        let json = pack.to_json()?;
        let parsed = RelayPack::from_json_str(&json)?;
        assert_eq!(parsed, pack);

        // CustomIec analytical check
        let custom = make_relay(
            "R-CUSTOM",
            RelayCurve::CustomIec {
                k: 10.0,
                alpha: 1.5,
            },
            100.0,
            0.5,
        );
        let t_custom = trip_time_s(&custom, 400.0)
            .ok_or_else(|| ProtectError::InvalidInput("expected custom trip".to_owned()))?;
        assert!((t_custom - 0.5 * 10.0 / (4.0_f64.powf(1.5) - 1.0)).abs() < 1e-12);

        // IEEE curve coordination + solve_upstream_tms roundtrip
        let ds_ieee = make_relay("R-DS", RelayCurve::IeeeVeryInverse, 150.0, 0.5);
        let us_tpl = make_relay("R-US", RelayCurve::IeeeVeryInverse, 300.0, 0.5);
        let tms_ieee = solve_upstream_tms(&ds_ieee, &us_tpl, 3000.0, 0.25)?;
        let mut us_ieee = us_tpl;
        us_ieee.time_multiplier = tms_ieee;
        let rep = check_coordination(
            &CoordinationPair {
                downstream: ds_ieee,
                upstream: us_ieee,
                min_cti_s: 0.25,
            },
            &[900.0, 1800.0, 3000.0],
        )?;
        assert!(rep.coordinated);
        assert!((rep.min_margin_s - 0.25).abs() < 1e-11);

        // Upstream fails to pick up when downstream trips -> CoordinationViolation
        let low_ds = make_relay("R-LOW", RelayCurve::IecStandardInverse, 50.0, 0.2);
        let high_us = make_relay("R-HIGH", RelayCurve::IecStandardInverse, 500.0, 0.4);
        assert!(matches!(
            check_coordination(
                &CoordinationPair {
                    downstream: low_ds,
                    upstream: high_us,
                    min_cti_s: 0.3,
                },
                &[200.0],
            ),
            Err(ProtectError::CoordinationViolation(_))
        ));

        Ok(())
    }
}
