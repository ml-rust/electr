//! IEC 60364 / IEC 60287 cable sizing, voltage drop, and adiabatic short-circuit withstand.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{ProtectError, check_non_negative, check_positive, check_unit_upper};

/// Conductor material governing resistivity, ampacity, and short-circuit thermal withstand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ConductorMaterial {
    /// Electrolytic annealed copper conductor.
    #[serde(alias = "copper", alias = "COPPER")]
    Copper,
    /// Electrical-grade aluminum conductor.
    #[serde(
        alias = "aluminum",
        alias = "ALUMINUM",
        alias = "Aluminium",
        alias = "aluminium",
        alias = "ALUMINIUM"
    )]
    Aluminum,
}

impl From<electr_core::ConductorMaterial> for ConductorMaterial {
    fn from(value: electr_core::ConductorMaterial) -> Self {
        match value {
            electr_core::ConductorMaterial::Copper => Self::Copper,
            electr_core::ConductorMaterial::Aluminium => Self::Aluminum,
        }
    }
}

impl From<ConductorMaterial> for electr_core::ConductorMaterial {
    fn from(value: ConductorMaterial) -> Self {
        match value {
            ConductorMaterial::Copper => Self::Copper,
            ConductorMaterial::Aluminum => Self::Aluminium,
        }
    }
}

/// Cable insulation polymer and maximum continuous conductor operating temperature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InsulationKind {
    /// Polyvinyl chloride (PVC) insulation rated to 70 deg C continuous operation.
    #[serde(alias = "pvc", alias = "PVC", alias = "Pvc", alias = "pvc70c")]
    Pvc70C,
    /// Cross-linked polyethylene (XLPE) insulation rated to 90 deg C continuous operation.
    #[serde(alias = "xlpe", alias = "XLPE", alias = "Xlpe", alias = "xlpe90c")]
    Xlpe90C,
}

impl InsulationKind {
    /// Returns the maximum continuous conductor temperature in deg C.
    #[must_use]
    pub const fn max_temp_c(self) -> f64 {
        match self {
            Self::Pvc70C => 70.0,
            Self::Xlpe90C => 90.0,
        }
    }
}

impl From<electr_core::InsulationType> for InsulationKind {
    fn from(value: electr_core::InsulationType) -> Self {
        match value {
            electr_core::InsulationType::Pvc => Self::Pvc70C,
            electr_core::InsulationType::Xlpe => Self::Xlpe90C,
        }
    }
}

impl From<InsulationKind> for electr_core::InsulationType {
    fn from(value: InsulationKind) -> Self {
        match value {
            InsulationKind::Pvc70C => Self::Pvc,
            InsulationKind::Xlpe90C => Self::Xlpe,
        }
    }
}

/// Reference cable installation method per IEC 60364-5-52.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum InstallationMethod {
    /// Clipped directly to a surface (IEC 60364-5-52 Method C, reference factor 1.00).
    #[default]
    #[serde(alias = "clipped_direct", alias = "method_c")]
    ClippedDirect,
    /// Enclosed in conduit or trunking (IEC 60364-5-52 Method B, typical factor 0.80).
    #[serde(alias = "in_conduit", alias = "method_b")]
    InConduit,
    /// Installed on a perforated cable tray in free air (IEC 60364-5-52 Method E, typical factor 1.05).
    #[serde(alias = "cable_tray", alias = "method_e")]
    CableTray,
    /// Buried directly in ground (IEC 60364-5-52 Method D2, typical factor 0.85).
    #[serde(alias = "buried_direct", alias = "method_d2")]
    BuriedDirect,
}

impl InstallationMethod {
    /// Returns the baseline IEC 60364-5-52 installation factor relative to Method C (`ClippedDirect`).
    #[must_use]
    pub const fn iec_reference_factor(self) -> f64 {
        match self {
            Self::ClippedDirect => 1.00,
            Self::InConduit => 0.80,
            Self::CableTray => 1.05,
            Self::BuriedDirect => 0.85,
        }
    }
}

/// Returns the IEC 60364-4-43 adiabatic short-circuit thermal factor `k` (`A*s^(1/2)/mm^2`).
///
/// Standard values for common conductor/insulation pairings:
/// - Copper / XLPE (90 -> 250 deg C): `143.0`
/// - Copper / PVC (70 -> 160 deg C): `115.0`
/// - Aluminum / XLPE (90 -> 250 deg C): `94.0`
/// - Aluminum / PVC (70 -> 160 deg C): `76.0`
#[must_use]
pub const fn thermal_k_factor(material: ConductorMaterial, insulation: InsulationKind) -> f64 {
    match (material, insulation) {
        (ConductorMaterial::Copper, InsulationKind::Xlpe90C) => 143.0,
        (ConductorMaterial::Copper, InsulationKind::Pvc70C) => 115.0,
        (ConductorMaterial::Aluminum, InsulationKind::Xlpe90C) => 94.0,
        (ConductorMaterial::Aluminum, InsulationKind::Pvc70C) => 76.0,
    }
}

/// Electrical and thermal parameters for one cable catalog entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CableSpec {
    /// Catalog identifier for this cable size and construction.
    pub code: String,
    /// Conductor material (`Copper` or `Aluminum`).
    pub material: ConductorMaterial,
    /// Insulation polymer (`Pvc70C` or `Xlpe90C`).
    pub insulation: InsulationKind,
    /// Optional specific installation method; `None` indicates Method C base rating.
    #[serde(default)]
    pub installation: Option<InstallationMethod>,
    /// Nominal conductor cross-sectional area in mm^2.
    #[serde(alias = "cross_section_mm2", alias = "mm2")]
    pub area_mm2: f64,
    /// Positive-sequence AC resistance at maximum continuous temperature in ohm/km.
    pub r_ohm_per_km: f64,
    /// Positive-sequence inductive reactance at nominal frequency in ohm/km.
    pub x_ohm_per_km: f64,
    /// Reference continuous current-carrying capacity in A before temperature/grouping derating.
    pub i_z_base_a: f64,
    /// IEC 60364-4-43 adiabatic short-circuit withstand constant `k` in A*s^(1/2)/mm^2.
    pub k_factor: f64,
}

impl CableSpec {
    /// Validates that all electrical and geometric ratings are physically valid.
    pub fn validate(&self) -> Result<(), ProtectError> {
        if self.code.trim().is_empty() {
            return Err(ProtectError::InvalidInput(
                "cable code must not be empty".to_owned(),
            ));
        }
        check_positive(self.area_mm2, "area_mm2")?;
        check_non_negative(self.r_ohm_per_km, "r_ohm_per_km")?;
        check_non_negative(self.x_ohm_per_km, "x_ohm_per_km")?;
        check_positive(self.i_z_base_a, "i_z_base_a")?;
        check_positive(self.k_factor, "k_factor")?;
        Ok(())
    }

    /// Converts an `electr_core::CableSpec` into an `electr_protect::CableSpec` using standard
    /// IEC 60364-4-43 `k_factor` defaults.
    pub fn try_from_core(spec: &electr_core::CableSpec) -> Result<Self, ProtectError> {
        spec.validate()?;
        let material = ConductorMaterial::from(spec.material);
        let insulation = InsulationKind::from(spec.insulation);
        let converted = Self {
            code: spec.code.clone(),
            material,
            insulation,
            installation: None,
            area_mm2: spec.area_mm2,
            r_ohm_per_km: spec.r_ohm_per_km,
            x_ohm_per_km: spec.x_ohm_per_km,
            i_z_base_a: spec.ampacity_a,
            k_factor: thermal_k_factor(material, insulation),
        };
        converted.validate()?;
        Ok(converted)
    }
}

fn default_installation_factors() -> BTreeMap<InstallationMethod, f64> {
    let mut map = BTreeMap::new();
    for method in [
        InstallationMethod::ClippedDirect,
        InstallationMethod::InConduit,
        InstallationMethod::CableTray,
        InstallationMethod::BuriedDirect,
    ] {
        map.insert(method, method.iec_reference_factor());
    }
    map
}

fn default_max_parallel() -> usize {
    4
}

/// JSON-serializable cable catalog pack with optional installation-method multipliers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CableCatalog {
    /// Catalog or regional standard pack name.
    pub name: String,
    /// Cable specifications sorted or listed for sizing selection.
    pub cables: Vec<CableSpec>,
    /// Multipliers applied when a [`CableSpec`] omits an explicit `installation` binding.
    #[serde(default = "default_installation_factors")]
    pub installation_factors: BTreeMap<InstallationMethod, f64>,
}

impl CableCatalog {
    /// Returns the built-in IEC 60228 / IEC 60364-5-52 metric cable catalog:
    /// Copper (`1.5..=630 mm^2`) and Aluminum (`16..=630 mm^2`), PVC 70 C and XLPE 90 C.
    #[must_use]
    pub fn iec_standard() -> Self {
        // (area_mm2, r_ohm_per_km, x_ohm_per_km, i_z_base_a) at 30 C Method C, 50 Hz.
        const CU_XLPE: &[(f64, f64, f64, f64)] = &[
            (1.5, 15.43, 0.115, 23.0),
            (2.5, 9.45, 0.107, 31.0),
            (4.0, 5.88, 0.100, 42.0),
            (6.0, 3.93, 0.094, 54.0),
            (10.0, 2.33, 0.088, 75.0),
            (16.0, 1.47, 0.084, 100.0),
            (25.0, 0.927, 0.081, 127.0),
            (35.0, 0.668, 0.079, 158.0),
            (50.0, 0.494, 0.077, 192.0),
            (70.0, 0.342, 0.075, 246.0),
            (95.0, 0.247, 0.074, 298.0),
            (120.0, 0.196, 0.073, 346.0),
            (150.0, 0.159, 0.072, 399.0),
            (185.0, 0.128, 0.072, 456.0),
            (240.0, 0.098, 0.071, 538.0),
            (300.0, 0.080, 0.071, 621.0),
            (400.0, 0.064, 0.070, 722.0),
            (500.0, 0.051, 0.069, 817.0),
            (630.0, 0.040, 0.068, 929.0),
        ];
        const CU_PVC: &[(f64, f64, f64, f64)] = &[
            (1.5, 14.48, 0.115, 17.5),
            (2.5, 8.87, 0.107, 24.0),
            (4.0, 5.52, 0.100, 32.0),
            (6.0, 3.69, 0.094, 41.0),
            (10.0, 2.19, 0.088, 57.0),
            (16.0, 1.38, 0.084, 76.0),
            (25.0, 0.870, 0.081, 96.0),
            (35.0, 0.627, 0.079, 119.0),
            (50.0, 0.463, 0.077, 144.0),
            (70.0, 0.321, 0.075, 184.0),
            (95.0, 0.231, 0.074, 223.0),
            (120.0, 0.184, 0.073, 259.0),
            (150.0, 0.149, 0.072, 299.0),
            (185.0, 0.120, 0.072, 341.0),
            (240.0, 0.092, 0.071, 403.0),
            (300.0, 0.075, 0.071, 464.0),
            (400.0, 0.060, 0.070, 541.0),
            (500.0, 0.048, 0.069, 615.0),
            (630.0, 0.038, 0.068, 698.0),
        ];
        const AL_XLPE: &[(f64, f64, f64, f64)] = &[
            (16.0, 2.45, 0.084, 77.0),
            (25.0, 1.54, 0.081, 97.0),
            (35.0, 1.11, 0.079, 120.0),
            (50.0, 0.822, 0.077, 146.0),
            (70.0, 0.568, 0.075, 187.0),
            (95.0, 0.411, 0.074, 227.0),
            (120.0, 0.325, 0.073, 263.0),
            (150.0, 0.265, 0.072, 304.0),
            (185.0, 0.211, 0.072, 347.0),
            (240.0, 0.162, 0.071, 409.0),
            (300.0, 0.130, 0.071, 471.0),
            (400.0, 0.103, 0.070, 546.0),
            (500.0, 0.082, 0.069, 625.0),
            (630.0, 0.065, 0.068, 715.0),
        ];
        const AL_PVC: &[(f64, f64, f64, f64)] = &[
            (16.0, 2.30, 0.084, 59.0),
            (25.0, 1.44, 0.081, 73.0),
            (35.0, 1.04, 0.079, 90.0),
            (50.0, 0.770, 0.077, 110.0),
            (70.0, 0.532, 0.075, 140.0),
            (95.0, 0.385, 0.074, 170.0),
            (120.0, 0.304, 0.073, 197.0),
            (150.0, 0.248, 0.072, 227.0),
            (185.0, 0.197, 0.072, 259.0),
            (240.0, 0.151, 0.071, 305.0),
            (300.0, 0.121, 0.071, 351.0),
            (400.0, 0.096, 0.070, 410.0),
            (500.0, 0.076, 0.069, 469.0),
            (630.0, 0.061, 0.068, 536.0),
        ];

        let mut cables =
            Vec::with_capacity(CU_XLPE.len() + CU_PVC.len() + AL_XLPE.len() + AL_PVC.len());
        for &(material, insulation, prefix, rows) in &[
            (
                ConductorMaterial::Copper,
                InsulationKind::Xlpe90C,
                "CU-XLPE",
                CU_XLPE,
            ),
            (
                ConductorMaterial::Copper,
                InsulationKind::Pvc70C,
                "CU-PVC",
                CU_PVC,
            ),
            (
                ConductorMaterial::Aluminum,
                InsulationKind::Xlpe90C,
                "AL-XLPE",
                AL_XLPE,
            ),
            (
                ConductorMaterial::Aluminum,
                InsulationKind::Pvc70C,
                "AL-PVC",
                AL_PVC,
            ),
        ] {
            let k_factor = thermal_k_factor(material, insulation);
            for &(area_mm2, r_ohm_per_km, x_ohm_per_km, i_z_base_a) in rows {
                let code = if (area_mm2 - area_mm2.round()).abs() < 1e-9 {
                    format!("{prefix}-{:.0}", area_mm2)
                } else {
                    format!("{prefix}-{area_mm2}")
                };
                cables.push(CableSpec {
                    code,
                    material,
                    insulation,
                    installation: None,
                    area_mm2,
                    r_ohm_per_km,
                    x_ohm_per_km,
                    i_z_base_a,
                    k_factor,
                });
            }
        }

        Self {
            name: "IEC 60228 / IEC 60364-5-52 Standard".to_owned(),
            cables,
            installation_factors: default_installation_factors(),
        }
    }

    /// Parses and validates a JSON cable catalog pack.
    pub fn from_json_str(json: &str) -> Result<Self, ProtectError> {
        let catalog: Self = serde_json::from_str(json)?;
        catalog.validate()?;
        Ok(catalog)
    }

    /// Serializes this cable catalog pack to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, ProtectError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Validates all cable entries, code uniqueness, and installation derating multipliers.
    pub fn validate(&self) -> Result<(), ProtectError> {
        let mut codes = HashSet::with_capacity(self.cables.len());
        for spec in &self.cables {
            spec.validate()?;
            if !codes.insert((spec.code.as_str(), spec.installation)) {
                return Err(ProtectError::InvalidInput(format!(
                    "duplicate cable entry for code '{}' and installation {:?}",
                    spec.code, spec.installation
                )));
            }
        }
        for (&method, &factor) in &self.installation_factors {
            if !factor.is_finite() || factor <= 0.0 {
                return Err(ProtectError::InvalidInput(format!(
                    "installation factor for {method:?} must be finite and positive, got {factor}"
                )));
            }
        }
        Ok(())
    }

    /// Returns the underlying slice of cable specifications for use with [`size_cable`].
    #[must_use]
    pub fn as_slice(&self) -> &[CableSpec] {
        &self.cables
    }

    /// Sizes a cable using this catalog's specs and configured installation multipliers.
    pub fn size(&self, input: &CableSizingInput) -> Result<CableSizingResult, ProtectError> {
        self.validate()?;
        let install_factor = self
            .installation_factors
            .get(&input.installation)
            .copied()
            .unwrap_or_else(|| input.installation.iec_reference_factor());
        size_cable_internal(input, &self.cables, Some(install_factor))
    }
}

/// Design parameters and constraints for IEC 60364 cable sizing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CableSizingInput {
    /// Design continuous load current `I_B` in A (`> 0`).
    pub i_b_a: f64,
    /// Circuit one-way route length in m (`>= 0`).
    pub length_m: f64,
    /// Nominal circuit voltage in V (`> 0`; line-to-line for three-phase, phase-to-neutral for single-phase).
    pub v_ll_v: f64,
    /// `true` for balanced three-phase circuits (`sqrt(3)` drop factor), `false` for single-phase (`2`).
    pub is_three_phase: bool,
    /// Load power factor `cos(phi)` in `(0, 1]`.
    pub cos_phi: f64,
    /// Ambient temperature correction factor `k_temp` (`> 0`).
    pub k_temp: f64,
    /// Grouping/bundling correction factor `k_group` in `(0, 1]`.
    pub k_group: f64,
    /// Maximum permissible voltage drop in percent `(0, 100]`.
    pub max_v_drop_pct: f64,
    /// Optional prospective symmetrical short-circuit current `I_sc` in A.
    #[serde(default)]
    pub i_sc_a: Option<f64>,
    /// Optional protective device fault-clearing time `t_clear` in s.
    #[serde(default)]
    pub t_clear_s: Option<f64>,
    /// Optional conductor material filter; `None` considers every material in the catalog.
    #[serde(default)]
    pub material: Option<ConductorMaterial>,
    /// Optional insulation kind filter; `None` considers every insulation kind in the catalog.
    #[serde(default)]
    pub insulation: Option<InsulationKind>,
    /// Installation method controlling derating or method-specific catalog matching.
    #[serde(default)]
    pub installation: InstallationMethod,
    /// Maximum number of identical parallel runs per phase (`>= 1`).
    #[serde(default = "default_max_parallel")]
    pub max_parallel: usize,
}

impl CableSizingInput {
    /// Validates physical and numerical invariants on all cable sizing inputs.
    pub fn validate(&self) -> Result<(), ProtectError> {
        check_positive(self.i_b_a, "i_b_a")?;
        check_non_negative(self.length_m, "length_m")?;
        check_positive(self.v_ll_v, "v_ll_v")?;
        check_unit_upper(self.cos_phi, "cos_phi")?;
        check_positive(self.k_temp, "k_temp")?;
        check_unit_upper(self.k_group, "k_group")?;
        if !self.max_v_drop_pct.is_finite()
            || self.max_v_drop_pct <= 0.0
            || self.max_v_drop_pct > 100.0
        {
            return Err(ProtectError::InvalidInput(format!(
                "max_v_drop_pct must be in (0, 100], got {}",
                self.max_v_drop_pct
            )));
        }
        match (self.i_sc_a, self.t_clear_s) {
            (Some(i_sc), Some(t_clear)) => {
                check_positive(i_sc, "i_sc_a")?;
                check_positive(t_clear, "t_clear_s")?;
            }
            (None, None) => {}
            _ => {
                return Err(ProtectError::InvalidInput(
                    "i_sc_a and t_clear_s must both be provided or both be None".to_owned(),
                ));
            }
        }
        if self.max_parallel == 0 {
            return Err(ProtectError::InvalidInput(
                "max_parallel must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Evaluation and selection output produced by cable sizing checks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CableSizingResult {
    /// Selected or evaluated cable specification.
    pub spec: CableSpec,
    /// Number of parallel cable runs per phase.
    pub n_parallel: usize,
    /// Total circuit derated continuous ampacity across all parallel runs in A.
    pub i_z_derated_a: f64,
    /// Circuit voltage drop magnitude in V at `i_b_a`.
    pub v_drop_v: f64,
    /// Circuit voltage drop as a percentage of `v_ll_v`.
    pub v_drop_pct: f64,
    /// Required minimum total conductor cross-section from adiabatic withstand in mm^2, if checked.
    pub s_min_thermal_mm2: Option<f64>,
    /// `true` when ampacity, voltage-drop, and adiabatic thermal checks all pass.
    pub passed: bool,
}

/// Evaluates a single `spec` at `n_parallel` runs against `input` without searching a catalog.
pub fn evaluate_cable(
    input: &CableSizingInput,
    spec: &CableSpec,
    n_parallel: usize,
) -> Result<CableSizingResult, ProtectError> {
    input.validate()?;
    spec.validate()?;
    if n_parallel == 0 {
        return Err(ProtectError::InvalidInput(
            "n_parallel must be at least 1".to_owned(),
        ));
    }
    let k_install = match spec.installation {
        Some(method) if method != input.installation => {
            return Err(ProtectError::InvalidInput(format!(
                "cable '{}' is rated for {:?}, not {:?}",
                spec.code, method, input.installation
            )));
        }
        Some(_) => 1.0,
        None => input.installation.iec_reference_factor(),
    };
    Ok(evaluate_with_install_factor(
        input, spec, n_parallel, k_install,
    ))
}

fn evaluate_with_install_factor(
    input: &CableSizingInput,
    spec: &CableSpec,
    n_parallel: usize,
    k_install: f64,
) -> CableSizingResult {
    let n_f = n_parallel as f64;
    let i_z_derated_a = n_f * spec.i_z_base_a * input.k_temp * input.k_group * k_install;

    let length_km = input.length_m * 1.0e-3;
    let sin_phi = (1.0 - input.cos_phi * input.cos_phi).max(0.0).sqrt();
    let phase_factor = if input.is_three_phase {
        3.0_f64.sqrt()
    } else {
        2.0
    };
    let z_eff = spec.r_ohm_per_km * input.cos_phi + spec.x_ohm_per_km * sin_phi;
    let v_drop_v = phase_factor * (input.i_b_a / n_f) * length_km * z_eff;
    let v_drop_pct = 100.0 * (v_drop_v / input.v_ll_v);

    let s_min_thermal_mm2 = match (input.i_sc_a, input.t_clear_s) {
        (Some(i_sc), Some(t_clear)) => Some((i_sc * t_clear.sqrt()) / spec.k_factor),
        _ => None,
    };

    let ampacity_ok = i_z_derated_a >= input.i_b_a;
    let vdrop_ok = v_drop_pct <= input.max_v_drop_pct;
    let thermal_ok = s_min_thermal_mm2.is_none_or(|s_min| n_f * spec.area_mm2 >= s_min);

    CableSizingResult {
        spec: spec.clone(),
        n_parallel,
        i_z_derated_a,
        v_drop_v,
        v_drop_pct,
        s_min_thermal_mm2,
        passed: ampacity_ok && vdrop_ok && thermal_ok,
    }
}

/// Selects the minimum-cross-section cable (and parallel run count if needed) from `catalog`
/// satisfying continuous ampacity, voltage drop, and optional adiabatic short-circuit withstand.
pub fn size_cable(
    input: &CableSizingInput,
    catalog: &[CableSpec],
) -> Result<CableSizingResult, ProtectError> {
    size_cable_internal(input, catalog, None)
}

fn size_cable_internal(
    input: &CableSizingInput,
    catalog: &[CableSpec],
    override_install_factor: Option<f64>,
) -> Result<CableSizingResult, ProtectError> {
    input.validate()?;
    if catalog.is_empty() {
        return Err(ProtectError::NoSuitableCable(
            "cable catalog is empty".to_owned(),
        ));
    }

    let mut candidates: Vec<&CableSpec> = Vec::new();
    for spec in catalog {
        spec.validate()?;
        if let Some(mat) = input.material
            && spec.material != mat
        {
            continue;
        }
        if let Some(ins) = input.insulation
            && spec.insulation != ins
        {
            continue;
        }
        if let Some(spec_method) = spec.installation
            && spec_method != input.installation
        {
            continue;
        }
        candidates.push(spec);
    }

    if candidates.is_empty() {
        return Err(ProtectError::NoSuitableCable(format!(
            "no catalog entries match material={:?}, insulation={:?}, installation={:?}",
            input.material, input.insulation, input.installation
        )));
    }

    candidates.sort_by(|a, b| {
        a.area_mm2
            .total_cmp(&b.area_mm2)
            .then_with(|| a.material.cmp(&b.material))
            .then_with(|| a.insulation.cmp(&b.insulation))
            .then_with(|| a.code.cmp(&b.code))
    });

    for n_parallel in 1..=input.max_parallel {
        for &spec in &candidates {
            let k_install = match spec.installation {
                Some(_) => 1.0,
                None => override_install_factor
                    .unwrap_or_else(|| input.installation.iec_reference_factor()),
            };
            let evaluated = evaluate_with_install_factor(input, spec, n_parallel, k_install);
            if evaluated.passed {
                return Ok(evaluated);
            }
        }
    }

    Err(ProtectError::NoSuitableCable(format!(
        "no cable up to {} parallel runs meets I_b={:.1} A, max_v_drop={:.2}%, thermal check={}",
        input.max_parallel,
        input.i_b_a,
        input.max_v_drop_pct,
        input.i_sc_a.is_some()
    )))
}

#[cfg(test)]
mod tests {
    use super::{
        CableCatalog, CableSizingInput, CableSpec, ConductorMaterial, InstallationMethod,
        InsulationKind, evaluate_cable, size_cable, thermal_k_factor,
    };
    use crate::error::ProtectError;

    fn base_input() -> CableSizingInput {
        CableSizingInput {
            i_b_a: 100.0,
            length_m: 100.0,
            v_ll_v: 400.0,
            is_three_phase: true,
            cos_phi: 0.8,
            k_temp: 1.0,
            k_group: 1.0,
            max_v_drop_pct: 5.0,
            i_sc_a: None,
            t_clear_s: None,
            material: Some(ConductorMaterial::Copper),
            insulation: Some(InsulationKind::Xlpe90C),
            installation: InstallationMethod::ClippedDirect,
            max_parallel: 4,
        }
    }

    #[test]
    fn three_phase_and_single_phase_voltage_drop_exact_analytical() -> Result<(), ProtectError> {
        let catalog = CableCatalog::iec_standard();
        let cu_95 = catalog
            .cables
            .iter()
            .find(|c| c.code == "CU-XLPE-95")
            .ok_or_else(|| ProtectError::InvalidInput("missing CU-XLPE-95".to_owned()))?;

        // 3-phase: sqrt(3) * I * L_km * (R cos phi + X sin phi)
        // R = 0.247, X = 0.074, cos = 0.8 -> sin = 0.6, I = 100 A, L = 100 m = 0.1 km
        let input_3ph = base_input();
        let res_3ph = evaluate_cable(&input_3ph, cu_95, 1)?;
        let expected_3ph_v = 3.0_f64.sqrt() * 100.0 * 0.1 * (0.247 * 0.8 + 0.074 * 0.6);
        assert!((res_3ph.v_drop_v - expected_3ph_v).abs() < 1e-12);
        assert!((res_3ph.v_drop_pct - (expected_3ph_v / 400.0) * 100.0).abs() < 1e-12);
        assert!(res_3ph.passed);

        // Single-phase: 2 * I * L_km * (R cos phi + X sin phi)
        let mut input_1ph = base_input();
        input_1ph.is_three_phase = false;
        input_1ph.v_ll_v = 230.0;
        let res_1ph = evaluate_cable(&input_1ph, cu_95, 1)?;
        let expected_1ph_v = 2.0 * 100.0 * 0.1 * (0.247 * 0.8 + 0.074 * 0.6);
        assert!((res_1ph.v_drop_v - expected_1ph_v).abs() < 1e-12);
        assert!((res_1ph.v_drop_pct - (expected_1ph_v / 230.0) * 100.0).abs() < 1e-12);

        Ok(())
    }

    #[test]
    fn derating_factors_and_adiabatic_short_circuit_force_upsizing() -> Result<(), ProtectError> {
        let catalog = CableCatalog::iec_standard();

        // Without derating or fault current, 100 A fits on CU-XLPE-16 (I_z_base = 100 A)
        // at short route length where voltage drop is within limit.
        let mut input = base_input();
        input.length_m = 10.0;
        let no_derate = size_cable(&input, catalog.as_slice())?;
        assert!((no_derate.spec.area_mm2 - 16.0).abs() < 1e-12);

        // Applying k_temp = 0.91 and k_group = 0.80 drops CU-XLPE-16 to 72.8 A and CU-XLPE-25
        // to 92.456 A, forcing selection of CU-XLPE-35 (158 * 0.91 * 0.80 = 115.024 A).
        input.k_temp = 0.91;
        input.k_group = 0.80;
        let derated = size_cable(&input, catalog.as_slice())?;
        assert!((derated.spec.area_mm2 - 35.0).abs() < 1e-12);
        assert!((derated.i_z_derated_a - 158.0 * 0.91 * 0.80).abs() < 1e-12);

        // Adiabatic constraint: I_sc = 18_000 A, t = 0.25 s, Cu XLPE k = 143
        // S_min = 18000 * sqrt(0.25) / 143 = 9000 / 143 = 62.937 mm^2 -> upsizes from 35 to 70 mm^2.
        input.i_sc_a = Some(18_000.0);
        input.t_clear_s = Some(0.25);
        let thermal_sized = size_cable(&input, catalog.as_slice())?;
        let expected_s_min = 18_000.0 * 0.25_f64.sqrt()
            / thermal_k_factor(ConductorMaterial::Copper, InsulationKind::Xlpe90C);
        assert_eq!(thermal_sized.s_min_thermal_mm2, Some(expected_s_min));
        assert!(expected_s_min > 62.0 && expected_s_min < 64.0);
        assert!((thermal_sized.spec.area_mm2 - 70.0).abs() < 1e-12);
        assert!(thermal_sized.passed);

        Ok(())
    }

    #[test]
    fn voltage_drop_upsizing_and_parallel_runs() -> Result<(), ProtectError> {
        let catalog = CableCatalog::iec_standard();
        let mut input = base_input();
        input.i_b_a = 100.0;
        input.length_m = 250.0;
        input.max_v_drop_pct = 2.0;
        let vdrop_sized = size_cable(&input, catalog.as_slice())?;
        assert!(vdrop_sized.v_drop_pct <= 2.0);
        assert!(vdrop_sized.spec.area_mm2 >= 120.0);
        assert_eq!(vdrop_sized.n_parallel, 1);

        // Very high load current requiring parallel runs of 630 mm^2
        input.i_b_a = 1500.0;
        input.length_m = 20.0;
        input.max_v_drop_pct = 5.0;
        let parallel_sized = size_cable(&input, catalog.as_slice())?;
        assert!(parallel_sized.n_parallel >= 2);
        assert!(parallel_sized.i_z_derated_a >= 1500.0);
        assert!(parallel_sized.passed);

        Ok(())
    }

    #[test]
    fn json_pack_roundtrip_and_error_cases() -> Result<(), ProtectError> {
        let std_cat = CableCatalog::iec_standard();
        std_cat.validate()?;

        // Check full range 1.5..=630 mm^2 and both materials/insulations exist
        assert!(std_cat.cables.iter().any(|c| c.code == "CU-XLPE-1.5"));
        assert!(std_cat.cables.iter().any(|c| c.code == "CU-PVC-630"));
        assert!(std_cat.cables.iter().any(|c| c.code == "AL-XLPE-16"));
        assert!(std_cat.cables.iter().any(|c| c.code == "AL-PVC-630"));

        let json = std_cat.to_json()?;
        let decoded = CableCatalog::from_json_str(&json)?;
        assert_eq!(decoded, std_cat);

        // Custom regional pack JSON override
        let custom_json = r#"{
            "name": "Regional-Pack",
            "cables": [
                {
                    "code": "REG-CU-16",
                    "material": "copper",
                    "insulation": "xlpe",
                    "area_mm2": 16.0,
                    "r_ohm_per_km": 1.45,
                    "x_ohm_per_km": 0.08,
                    "i_z_base_a": 95.0,
                    "k_factor": 143.0
                }
            ]
        }"#;
        let custom_pack = CableCatalog::from_json_str(custom_json)?;
        let mut input = base_input();
        input.i_b_a = 70.0;
        input.length_m = 20.0;
        let res = custom_pack.size(&input)?;
        assert_eq!(res.spec.code, "REG-CU-16");

        // Impossible current exceeds max_parallel=1
        input.i_b_a = 500.0;
        input.max_parallel = 1;
        assert!(matches!(
            custom_pack.size(&input),
            Err(ProtectError::NoSuitableCable(_))
        ));

        // Partial fault specification rejected
        input.i_sc_a = Some(10_000.0);
        input.t_clear_s = None;
        assert!(matches!(
            size_cable(&input, std_cat.as_slice()),
            Err(ProtectError::InvalidInput(_))
        ));

        let empty: [CableSpec; 0] = [];
        input.i_sc_a = None;
        assert!(matches!(
            size_cable(&input, &empty),
            Err(ProtectError::NoSuitableCable(_))
        ));

        Ok(())
    }

    #[test]
    fn catalog_monotonicity_installation_methods_and_core_conversion() -> Result<(), ProtectError> {
        let std_cat = CableCatalog::iec_standard();
        for material in [ConductorMaterial::Copper, ConductorMaterial::Aluminum] {
            for insulation in [InsulationKind::Pvc70C, InsulationKind::Xlpe90C] {
                let family: Vec<&CableSpec> = std_cat
                    .cables
                    .iter()
                    .filter(|c| c.material == material && c.insulation == insulation)
                    .collect();
                assert!(!family.is_empty());
                for pair in family.windows(2) {
                    let (Some(&prev), Some(&next)) = (pair.first(), pair.get(1)) else {
                        return Err(ProtectError::InvalidInput("bad window".to_owned()));
                    };
                    assert!(next.area_mm2 > prev.area_mm2);
                    assert!(next.i_z_base_a > prev.i_z_base_a);
                    assert!(next.r_ohm_per_km < prev.r_ohm_per_km);
                }
            }
        }

        // Aluminum PVC k=76 adiabatic check & InConduit derating
        let mut al_input = base_input();
        al_input.i_b_a = 80.0;
        al_input.length_m = 15.0;
        al_input.material = Some(ConductorMaterial::Aluminum);
        al_input.insulation = Some(InsulationKind::Pvc70C);
        al_input.installation = InstallationMethod::InConduit;
        al_input.i_sc_a = Some(6_000.0);
        al_input.t_clear_s = Some(0.25);
        let al_res = size_cable(&al_input, std_cat.as_slice())?;
        let expected_al_s_min = 6_000.0 * 0.25_f64.sqrt() / 76.0;
        assert_eq!(al_res.s_min_thermal_mm2, Some(expected_al_s_min));
        assert!(al_res.spec.area_mm2 >= expected_al_s_min);
        assert!(al_res.passed);

        // Conversion from electr_core::CableTable preserves ratings and k_factor
        let core_table = electr_core::CableTable::iec_baseline_table();
        let core_95 = core_table
            .find_by_code("CU-XLPE-95")
            .ok_or_else(|| ProtectError::InvalidInput("missing core CU-XLPE-95".to_owned()))?;
        let converted = CableSpec::try_from_core(core_95)?;
        assert_eq!(converted.material, ConductorMaterial::Copper);
        assert_eq!(converted.insulation, InsulationKind::Xlpe90C);
        assert!((converted.k_factor - 143.0).abs() < 1e-12);
        assert!((converted.i_z_base_a - core_95.ampacity_a).abs() < 1e-12);

        Ok(())
    }
}
