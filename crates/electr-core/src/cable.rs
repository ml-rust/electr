//! Conductor specifications, ambient derating curves, and JSON-driven cable catalogs.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::complex::Complex64;
use crate::error::{ElectrError, check_finite, check_non_negative, check_positive};

/// Cable conductor metallurgy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConductorMaterial {
    /// Electrolytic annealed copper conductor.
    #[serde(alias = "copper", alias = "COPPER")]
    Copper,
    /// Electrical-grade aluminium conductor.
    #[serde(
        alias = "aluminium",
        alias = "ALUMINIUM",
        alias = "aluminum",
        alias = "Aluminum",
        alias = "ALUMINUM"
    )]
    Aluminium,
}

/// Cable insulation polymer family governing thermal rating and ambient derating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InsulationType {
    /// Polyvinyl chloride (PVC) insulation, typically 70 deg C maximum continuous rating.
    #[serde(alias = "pvc", alias = "PVC")]
    Pvc,
    /// Cross-linked polyethylene (XLPE) insulation, typically 90 deg C maximum continuous rating.
    #[serde(alias = "xlpe", alias = "XLPE")]
    Xlpe,
}

/// Electrical and thermal parameters for a single cable size in SI/catalog units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CableSpec {
    /// Unique catalog code identifying this cable specification.
    pub code: String,
    /// Nominal conductor cross-sectional area in mm^2.
    pub area_mm2: f64,
    /// Conductor material.
    pub material: ConductorMaterial,
    /// Insulation material.
    pub insulation: InsulationType,
    /// Positive-sequence AC resistance at continuous operating temperature in ohm/km.
    pub r_ohm_per_km: f64,
    /// Positive-sequence inductive reactance at nominal system frequency in ohm/km.
    pub x_ohm_per_km: f64,
    /// Reference continuous current-carrying capacity in A at the curve reference temperature.
    pub ampacity_a: f64,
    /// Maximum continuous conductor temperature in deg C.
    pub max_temp_c: f64,
}

impl CableSpec {
    /// Validates physical admissibility of the cable specification.
    pub fn validate(&self) -> Result<(), ElectrError> {
        if self.code.trim().is_empty() {
            return Err(ElectrError::InvalidParameter(
                "cable code must not be empty".to_owned(),
            ));
        }
        check_positive(self.area_mm2, "area_mm2")?;
        check_non_negative(self.r_ohm_per_km, "r_ohm_per_km")?;
        check_non_negative(self.x_ohm_per_km, "x_ohm_per_km")?;
        check_positive(self.ampacity_a, "ampacity_a")?;
        check_positive(self.max_temp_c, "max_temp_c")?;
        Ok(())
    }

    /// Computes total positive-sequence series impedance `(R + jX)` in ohms for `length_m` meters.
    pub fn z_ohm(&self, length_m: f64) -> Result<Complex64, ElectrError> {
        check_non_negative(length_m, "length_m")?;
        let length_km = length_m * 1.0e-3;
        Ok(Complex64::new(
            self.r_ohm_per_km * length_km,
            self.x_ohm_per_km * length_km,
        ))
    }
}

/// Piecewise-linear ambient temperature derating curve `k_t(ambient_c)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmbientDeratingCurve {
    /// Reference ambient temperature in deg C at which `k_t == 1.0`.
    pub ref_temp_c: f64,
    /// Strictly ascending `(ambient_temp_c, derating_factor)` breakpoints.
    pub points: Vec<(f64, f64)>,
}

impl AmbientDeratingCurve {
    /// Validates that the curve is non-empty, strictly ascending in temperature, and non-negative.
    pub fn validate(&self) -> Result<(), ElectrError> {
        check_finite(self.ref_temp_c, "ref_temp_c")?;
        if self.points.is_empty() {
            return Err(ElectrError::InvalidParameter(
                "ambient derating curve must contain at least one point".to_owned(),
            ));
        }
        let mut prev_temp: Option<f64> = None;
        for &(temp_c, factor) in &self.points {
            check_finite(temp_c, "derating curve temperature")?;
            check_non_negative(factor, "derating curve factor")?;
            if let Some(prev) = prev_temp
                && temp_c <= prev
            {
                return Err(ElectrError::InvalidParameter(format!(
                    "derating temperatures must strictly increase: {prev} before {temp_c}"
                )));
            }
            prev_temp = Some(temp_c);
        }
        Ok(())
    }

    /// Evaluates the ambient temperature derating factor `k_t` via piecewise-linear interpolation.
    pub fn factor(&self, ambient_c: f64) -> Result<f64, ElectrError> {
        self.validate()?;
        check_finite(ambient_c, "ambient_c")?;

        let Some(&(min_t, min_k)) = self.points.first() else {
            return Err(ElectrError::InvalidParameter(
                "ambient derating curve must contain at least one point".to_owned(),
            ));
        };
        let Some(&(max_t, _)) = self.points.last() else {
            return Err(ElectrError::InvalidParameter(
                "ambient derating curve must contain at least one point".to_owned(),
            ));
        };

        if ambient_c < min_t || ambient_c > max_t {
            return Err(ElectrError::InvalidParameter(format!(
                "ambient temperature {ambient_c} C is outside curve domain [{min_t}, {max_t}] C"
            )));
        }

        if self.points.len() == 1 {
            return Ok(min_k);
        }

        for (&(t0, k0), &(t1, k1)) in self.points.iter().zip(self.points.iter().skip(1)) {
            if ambient_c <= t1 {
                let frac = (ambient_c - t0) / (t1 - t0);
                return Ok(k0 + frac * (k1 - k0));
            }
        }

        Err(ElectrError::InvalidParameter(format!(
            "ambient temperature {ambient_c} C could not be interpolated"
        )))
    }
}

/// Config-driven catalog of cable specifications and ambient temperature derating curves.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CableTable {
    /// Available cable specifications.
    pub cables: Vec<CableSpec>,
    /// Ambient temperature derating curves keyed by insulation type.
    pub derating_curves: BTreeMap<InsulationType, AmbientDeratingCurve>,
}

impl CableTable {
    /// Parses and validates a JSON cable catalog pack.
    pub fn from_json_str(json: &str) -> Result<Self, ElectrError> {
        let table: Self = serde_json::from_str(json)?;
        table.validate()?;
        Ok(table)
    }

    /// Serializes this cable catalog to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, ElectrError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Validates all cable specs, uniqueness of catalog codes, and all derating curves.
    pub fn validate(&self) -> Result<(), ElectrError> {
        let mut codes = HashSet::with_capacity(self.cables.len());
        for spec in &self.cables {
            spec.validate()?;
            if !codes.insert(spec.code.as_str()) {
                return Err(ElectrError::DuplicateId(format!("cable {}", spec.code)));
            }
        }
        for curve in self.derating_curves.values() {
            curve.validate()?;
        }
        Ok(())
    }

    /// Returns the baseline IEC 60364-5-52 XLPE cable catalog (Cu 1.5..=400 mm^2, Al 16..=400 mm^2)
    /// and IEC 60364-5-52 Table B.52.14 ambient air derating curves at 30 deg C reference.
    #[must_use]
    pub fn iec_baseline_table() -> Self {
        // IEC 60364-5-52 Method C (three loaded XLPE 90 C conductors at 30 C ambient),
        // with IEC 60228 Class 2 conductor resistance scaled to 90 C and 50 Hz cable reactance.
        const BASELINE_SPECS: &[(&str, f64, ConductorMaterial, f64, f64, f64)] = &[
            (
                "CU-XLPE-1.5",
                1.5,
                ConductorMaterial::Copper,
                15.43,
                0.115,
                23.0,
            ),
            (
                "CU-XLPE-2.5",
                2.5,
                ConductorMaterial::Copper,
                9.45,
                0.107,
                31.0,
            ),
            (
                "CU-XLPE-4",
                4.0,
                ConductorMaterial::Copper,
                5.88,
                0.100,
                42.0,
            ),
            (
                "CU-XLPE-6",
                6.0,
                ConductorMaterial::Copper,
                3.93,
                0.094,
                54.0,
            ),
            (
                "CU-XLPE-10",
                10.0,
                ConductorMaterial::Copper,
                2.33,
                0.088,
                75.0,
            ),
            (
                "CU-XLPE-16",
                16.0,
                ConductorMaterial::Copper,
                1.47,
                0.084,
                100.0,
            ),
            (
                "CU-XLPE-25",
                25.0,
                ConductorMaterial::Copper,
                0.927,
                0.081,
                127.0,
            ),
            (
                "CU-XLPE-35",
                35.0,
                ConductorMaterial::Copper,
                0.668,
                0.079,
                158.0,
            ),
            (
                "CU-XLPE-50",
                50.0,
                ConductorMaterial::Copper,
                0.494,
                0.077,
                192.0,
            ),
            (
                "CU-XLPE-70",
                70.0,
                ConductorMaterial::Copper,
                0.342,
                0.075,
                246.0,
            ),
            (
                "CU-XLPE-95",
                95.0,
                ConductorMaterial::Copper,
                0.247,
                0.074,
                298.0,
            ),
            (
                "CU-XLPE-120",
                120.0,
                ConductorMaterial::Copper,
                0.196,
                0.073,
                346.0,
            ),
            (
                "CU-XLPE-150",
                150.0,
                ConductorMaterial::Copper,
                0.159,
                0.072,
                399.0,
            ),
            (
                "CU-XLPE-185",
                185.0,
                ConductorMaterial::Copper,
                0.128,
                0.072,
                456.0,
            ),
            (
                "CU-XLPE-240",
                240.0,
                ConductorMaterial::Copper,
                0.098,
                0.071,
                538.0,
            ),
            (
                "CU-XLPE-300",
                300.0,
                ConductorMaterial::Copper,
                0.080,
                0.071,
                621.0,
            ),
            (
                "CU-XLPE-400",
                400.0,
                ConductorMaterial::Copper,
                0.064,
                0.070,
                722.0,
            ),
            (
                "AL-XLPE-16",
                16.0,
                ConductorMaterial::Aluminium,
                2.45,
                0.084,
                77.0,
            ),
            (
                "AL-XLPE-25",
                25.0,
                ConductorMaterial::Aluminium,
                1.54,
                0.081,
                97.0,
            ),
            (
                "AL-XLPE-35",
                35.0,
                ConductorMaterial::Aluminium,
                1.11,
                0.079,
                120.0,
            ),
            (
                "AL-XLPE-50",
                50.0,
                ConductorMaterial::Aluminium,
                0.822,
                0.077,
                146.0,
            ),
            (
                "AL-XLPE-70",
                70.0,
                ConductorMaterial::Aluminium,
                0.568,
                0.075,
                187.0,
            ),
            (
                "AL-XLPE-95",
                95.0,
                ConductorMaterial::Aluminium,
                0.411,
                0.074,
                227.0,
            ),
            (
                "AL-XLPE-120",
                120.0,
                ConductorMaterial::Aluminium,
                0.325,
                0.073,
                263.0,
            ),
            (
                "AL-XLPE-150",
                150.0,
                ConductorMaterial::Aluminium,
                0.265,
                0.072,
                304.0,
            ),
            (
                "AL-XLPE-185",
                185.0,
                ConductorMaterial::Aluminium,
                0.211,
                0.072,
                347.0,
            ),
            (
                "AL-XLPE-240",
                240.0,
                ConductorMaterial::Aluminium,
                0.162,
                0.071,
                409.0,
            ),
            (
                "AL-XLPE-300",
                300.0,
                ConductorMaterial::Aluminium,
                0.130,
                0.071,
                471.0,
            ),
            (
                "AL-XLPE-400",
                400.0,
                ConductorMaterial::Aluminium,
                0.103,
                0.070,
                546.0,
            ),
        ];

        let cables = BASELINE_SPECS
            .iter()
            .map(
                |&(code, area_mm2, material, r_ohm_per_km, x_ohm_per_km, ampacity_a)| CableSpec {
                    code: code.to_owned(),
                    area_mm2,
                    material,
                    insulation: InsulationType::Xlpe,
                    r_ohm_per_km,
                    x_ohm_per_km,
                    ampacity_a,
                    max_temp_c: 90.0,
                },
            )
            .collect();

        let mut derating_curves = BTreeMap::new();
        derating_curves.insert(
            InsulationType::Pvc,
            AmbientDeratingCurve {
                ref_temp_c: 30.0,
                points: vec![
                    (10.0, 1.22),
                    (15.0, 1.17),
                    (20.0, 1.12),
                    (25.0, 1.06),
                    (30.0, 1.00),
                    (35.0, 0.94),
                    (40.0, 0.87),
                    (45.0, 0.79),
                    (50.0, 0.71),
                    (55.0, 0.61),
                    (60.0, 0.50),
                ],
            },
        );
        derating_curves.insert(
            InsulationType::Xlpe,
            AmbientDeratingCurve {
                ref_temp_c: 30.0,
                points: vec![
                    (10.0, 1.15),
                    (15.0, 1.12),
                    (20.0, 1.08),
                    (25.0, 1.04),
                    (30.0, 1.00),
                    (35.0, 0.96),
                    (40.0, 0.91),
                    (45.0, 0.87),
                    (50.0, 0.82),
                    (55.0, 0.76),
                    (60.0, 0.71),
                    (65.0, 0.65),
                    (70.0, 0.58),
                    (75.0, 0.50),
                    (80.0, 0.41),
                ],
            },
        );

        Self {
            cables,
            derating_curves,
        }
    }

    /// Finds a cable specification by its exact catalog code.
    #[must_use]
    pub fn find_by_code(&self, code: &str) -> Option<&CableSpec> {
        self.cables.iter().find(|spec| spec.code == code)
    }

    /// Looks up a cable specification by material, insulation type, and nominal area in mm^2.
    #[must_use]
    pub fn lookup(
        &self,
        material: ConductorMaterial,
        insulation: InsulationType,
        area_mm2: f64,
    ) -> Option<&CableSpec> {
        self.cables.iter().find(|spec| {
            spec.material == material
                && spec.insulation == insulation
                && (spec.area_mm2 - area_mm2).abs() <= 1.0e-9
        })
    }

    /// Returns the ambient temperature derating curve for the requested insulation type.
    pub fn derating_curve(
        &self,
        insulation: InsulationType,
    ) -> Result<&AmbientDeratingCurve, ElectrError> {
        self.derating_curves.get(&insulation).ok_or_else(|| {
            ElectrError::InvalidParameter(format!(
                "no ambient derating curve configured for {insulation:?}"
            ))
        })
    }

    /// Computes derated continuous ampacity `I_z = I_ref * k_t(ambient_c) * grouping_factor`.
    pub fn derated_ampacity_a(
        &self,
        spec: &CableSpec,
        ambient_c: f64,
        grouping_factor: f64,
    ) -> Result<f64, ElectrError> {
        check_positive(spec.ampacity_a, "ampacity_a")?;
        if !grouping_factor.is_finite() || grouping_factor <= 0.0 || grouping_factor > 1.0 {
            return Err(ElectrError::InvalidParameter(format!(
                "grouping_factor must be in (0, 1], got {grouping_factor}"
            )));
        }
        let curve = self.derating_curve(spec.insulation)?;
        let k_t = curve.factor(ambient_c)?;
        Ok(spec.ampacity_a * k_t * grouping_factor)
    }
}

#[cfg(test)]
mod tests {
    use super::{AmbientDeratingCurve, CableSpec, CableTable, ConductorMaterial, InsulationType};
    use crate::error::ElectrError;

    #[test]
    fn iec_baseline_lookup_and_monotonicity() -> Result<(), ElectrError> {
        let table = CableTable::iec_baseline_table();
        table.validate()?;

        let cu_min = table
            .lookup(ConductorMaterial::Copper, InsulationType::Xlpe, 1.5)
            .ok_or_else(|| ElectrError::InvalidParameter("missing Cu 1.5 mm2".to_owned()))?;
        assert_eq!(cu_min.code, "CU-XLPE-1.5");
        assert!((cu_min.ampacity_a - 23.0).abs() < 1e-12);

        let cu_max = table
            .lookup(ConductorMaterial::Copper, InsulationType::Xlpe, 400.0)
            .ok_or_else(|| ElectrError::InvalidParameter("missing Cu 400 mm2".to_owned()))?;
        assert_eq!(cu_max.code, "CU-XLPE-400");

        let al_95 = table
            .find_by_code("AL-XLPE-95")
            .ok_or_else(|| ElectrError::InvalidParameter("missing AL-XLPE-95".to_owned()))?;
        assert_eq!(al_95.material, ConductorMaterial::Aluminium);
        assert!((al_95.ampacity_a - 227.0).abs() < 1e-12);

        for material in [ConductorMaterial::Copper, ConductorMaterial::Aluminium] {
            let filtered: Vec<&CableSpec> = table
                .cables
                .iter()
                .filter(|c| c.material == material)
                .collect();
            for pair in filtered.windows(2) {
                let (Some(&prev), Some(&next)) = (pair.first(), pair.get(1)) else {
                    return Err(ElectrError::InvalidParameter("bad window".to_owned()));
                };
                assert!(next.area_mm2 > prev.area_mm2);
                assert!(next.ampacity_a > prev.ampacity_a);
                assert!(next.r_ohm_per_km < prev.r_ohm_per_km);
            }
        }
        Ok(())
    }

    #[test]
    fn ambient_interpolation_and_tropical_derating() -> Result<(), ElectrError> {
        let table = CableTable::iec_baseline_table();
        let cu_95 = table
            .find_by_code("CU-XLPE-95")
            .ok_or_else(|| ElectrError::InvalidParameter("missing CU-XLPE-95".to_owned()))?;

        // 30 C reference temperature: k_t == 1.0
        let amp_30 = table.derated_ampacity_a(cu_95, 30.0, 1.0)?;
        assert!((amp_30 - cu_95.ampacity_a).abs() < 1e-12);

        // 35 C tropical ambient: IEC XLPE k_t == 0.96
        let amp_35 = table.derated_ampacity_a(cu_95, 35.0, 1.0)?;
        assert!((amp_35 - cu_95.ampacity_a * 0.96).abs() < 1e-12);
        assert!(amp_35 < amp_30);

        // Linear interpolation midway at 32.5 C -> k_t = 0.98
        let amp_32_5 = table.derated_ampacity_a(cu_95, 32.5, 0.8)?;
        assert!((amp_32_5 - cu_95.ampacity_a * 0.98 * 0.8).abs() < 1e-12);

        let z_100m = cu_95.z_ohm(100.0)?;
        assert!((z_100m.re - 0.0247).abs() < 1e-12);
        assert!((z_100m.im - 0.0074).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn derating_validation_and_json_config_pack_roundtrip() -> Result<(), ElectrError> {
        let table = CableTable::iec_baseline_table();
        let json = table.to_json()?;
        let parsed = CableTable::from_json_str(&json)?;
        assert_eq!(parsed, table);

        let cu_95 = parsed
            .find_by_code("CU-XLPE-95")
            .ok_or_else(|| ElectrError::InvalidParameter("missing CU-XLPE-95".to_owned()))?;

        assert!(matches!(
            parsed.derated_ampacity_a(cu_95, 95.0, 1.0),
            Err(ElectrError::InvalidParameter(_))
        ));
        assert!(matches!(
            parsed.derated_ampacity_a(cu_95, 30.0, 0.0),
            Err(ElectrError::InvalidParameter(_))
        ));
        assert!(matches!(
            parsed.derated_ampacity_a(cu_95, 30.0, 1.2),
            Err(ElectrError::InvalidParameter(_))
        ));

        let custom_json = r#"{
            "cables": [
                {
                    "code": "CUSTOM-PVC-10",
                    "area_mm2": 10.0,
                    "material": "copper",
                    "insulation": "pvc",
                    "r_ohm_per_km": 2.15,
                    "x_ohm_per_km": 0.09,
                    "ampacity_a": 50.0,
                    "max_temp_c": 70.0
                }
            ],
            "derating_curves": {
                "pvc": {
                    "ref_temp_c": 40.0,
                    "points": [[30.0, 1.15], [40.0, 1.0], [50.0, 0.82]]
                }
            }
        }"#;
        let custom = CableTable::from_json_str(custom_json)?;
        let spec = custom
            .find_by_code("CUSTOM-PVC-10")
            .ok_or_else(|| ElectrError::InvalidParameter("missing CUSTOM-PVC-10".to_owned()))?;
        let derated_40 = custom.derated_ampacity_a(spec, 40.0, 1.0)?;
        assert!((derated_40 - 50.0).abs() < 1e-12);

        let bad_curve = AmbientDeratingCurve {
            ref_temp_c: 30.0,
            points: vec![(30.0, 1.0), (25.0, 1.05)],
        };
        assert!(matches!(
            bad_curve.validate(),
            Err(ElectrError::InvalidParameter(_))
        ));

        Ok(())
    }
}
