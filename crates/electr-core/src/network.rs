//! Canonical SI/per-unit power network model, topological validation, and JSON serialization.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::complex::Complex64;
use crate::error::{ElectrError, check_finite, check_non_negative, check_positive};
use crate::ids::{BranchId, BusId, GeneratorId, LoadId};

/// Steady-state power-flow bus classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BusKind {
    /// Reference (swing) bus with specified voltage magnitude and phase angle.
    #[serde(alias = "slack", alias = "SLACK")]
    Slack,
    /// Generator (voltage-controlled) bus with specified active power and voltage magnitude.
    #[serde(alias = "pv", alias = "PV")]
    Pv,
    /// Load bus with specified active and reactive power injections.
    #[serde(alias = "pq", alias = "PQ")]
    Pq,
}

/// Electrical network bus with per-unit voltage state, limits, and static shunt admittance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bus {
    /// Unique bus identifier.
    pub id: BusId,
    /// Human-readable bus label.
    pub name: String,
    /// Power-flow bus type (`Slack`, `Pv`, or `Pq`).
    pub kind: BusKind,
    /// Line-to-line nominal base voltage in kV (`> 0`).
    pub base_kv: f64,
    /// Voltage magnitude in per-unit (`> 0`).
    pub v_mag_pu: f64,
    /// Voltage phase angle in radians.
    pub v_ang_rad: f64,
    /// Minimum permissible steady-state voltage magnitude in per-unit (`> 0`).
    pub v_min_pu: f64,
    /// Maximum permissible steady-state voltage magnitude in per-unit (`>= v_min_pu`).
    pub v_max_pu: f64,
    /// Shunt conductance to ground in per-unit on network MVA base.
    pub shunt_g_pu: f64,
    /// Shunt susceptance to ground in per-unit on network MVA base (positive = capacitive).
    pub shunt_b_pu: f64,
}

impl Bus {
    /// Creates a bus with nominal flat-start voltage (`1.0 < 0.0` p.u.), `0.95..=1.05` p.u. limits,
    /// and zero shunt admittance.
    #[must_use]
    pub fn new(id: BusId, name: impl Into<String>, kind: BusKind, base_kv: f64) -> Self {
        Self {
            id,
            name: name.into(),
            kind,
            base_kv,
            v_mag_pu: 1.0,
            v_ang_rad: 0.0,
            v_min_pu: 0.95,
            v_max_pu: 1.05,
            shunt_g_pu: 0.0,
            shunt_b_pu: 0.0,
        }
    }
}

/// Physical model and sequence-network parameters of a two-terminal branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BranchKind {
    /// Overhead line or underground cable modeled as a nominal pi-section.
    Line {
        /// Positive-sequence series resistance in per-unit.
        r_pu: f64,
        /// Positive-sequence series reactance in per-unit.
        x_pu: f64,
        /// Total line charging susceptance in per-unit (split equally at each terminal).
        b_charging_pu: f64,
        /// Zero-sequence series resistance in per-unit.
        r0_pu: f64,
        /// Zero-sequence series reactance in per-unit.
        x0_pu: f64,
        /// Continuous thermal rating in MVA (`0.0` indicates unrated).
        rating_mva: f64,
    },
    /// Two-winding power transformer with off-nominal tap ratio and phase shift.
    Transformer {
        /// Positive-sequence winding resistance in per-unit on network base.
        r_pu: f64,
        /// Positive-sequence leakage reactance in per-unit on network base.
        x_pu: f64,
        /// Zero-sequence resistance in per-unit on network base.
        r0_pu: f64,
        /// Zero-sequence reactance in per-unit on network base.
        x0_pu: f64,
        /// Off-nominal turns ratio on the `from` winding relative to the `to` winding (`> 0`).
        tap_ratio: f64,
        /// Phase-shift angle in radians (positive shifts `from` relative to `to`).
        phase_shift_rad: f64,
        /// Continuous thermal rating in MVA (`0.0` indicates unrated).
        rating_mva: f64,
        /// IEC 60076 vector group designation (e.g. `"Dyn11"` or `"YNyn0"`).
        vector_group: String,
    },
}

/// Directed two-terminal network branch connecting `from` to `to`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Branch {
    /// Unique branch identifier.
    pub id: BranchId,
    /// Sending-end bus identifier (tap side for transformers).
    pub from: BusId,
    /// Receiving-end bus identifier.
    pub to: BusId,
    /// Branch type and electrical parameters.
    pub kind: BranchKind,
    /// Whether this branch is closed and energized.
    pub in_service: bool,
}

/// Synchronous or inverter-interfaced generating unit connected to a bus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Generator {
    /// Unique generator identifier.
    pub id: GeneratorId,
    /// Terminal bus identifier.
    pub bus: BusId,
    /// Scheduled active power output in MW.
    pub p_mw: f64,
    /// Initial reactive power output in Mvar.
    pub q_mvar: f64,
    /// Minimum reactive power capability in Mvar.
    pub q_min_mvar: f64,
    /// Maximum reactive power capability in Mvar.
    pub q_max_mvar: f64,
    /// Voltage magnitude setpoint in per-unit (`> 0`).
    pub v_set_pu: f64,
    /// Subtransient direct-axis reactance `X''_d` in per-unit on machine or network base.
    pub xd_subtransient_pu: f64,
    /// Negative-sequence reactance `X_2` in per-unit.
    pub x2_pu: f64,
    /// Zero-sequence reactance `X_0` in per-unit.
    pub x0_pu: f64,
    /// Machine rated apparent power in MVA.
    pub s_rated_mva: f64,
}

/// Constant-power electrical load connected to a bus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Load {
    /// Unique load identifier.
    pub id: LoadId,
    /// Terminal bus identifier.
    pub bus: BusId,
    /// Nominal active power demand in MW.
    pub p_mw: f64,
    /// Nominal reactive power demand in Mvar.
    pub q_mvar: f64,
    /// Positive load diversity/coincidence multiplier (`> 0`).
    pub diversity_factor: f64,
}

/// Complete AC power network model in per-unit on a shared MVA system base.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowerNetwork {
    /// Network or case title.
    pub name: String,
    /// Three-phase system apparent power base `S_base` in MVA (`> 0`).
    pub base_mva: f64,
    /// Nominal system frequency in Hz (`> 0`).
    pub freq_hz: f64,
    /// Buses indexed by [`BusId`].
    pub buses: BTreeMap<BusId, Bus>,
    /// Branches (lines, cables, and transformers) indexed by [`BranchId`].
    pub branches: BTreeMap<BranchId, Branch>,
    /// Generators indexed by [`GeneratorId`].
    pub generators: BTreeMap<GeneratorId, Generator>,
    /// Loads indexed by [`LoadId`].
    pub loads: BTreeMap<LoadId, Load>,
}

impl PowerNetwork {
    /// Creates an empty network with the given name, three-phase MVA base, and nominal frequency.
    #[must_use]
    pub fn new(name: impl Into<String>, base_mva: f64, freq_hz: f64) -> Self {
        Self {
            name: name.into(),
            base_mva,
            freq_hz,
            buses: BTreeMap::new(),
            branches: BTreeMap::new(),
            generators: BTreeMap::new(),
            loads: BTreeMap::new(),
        }
    }

    /// Inserts a bus, rejecting duplicate [`BusId`] values.
    pub fn add_bus(&mut self, bus: Bus) -> Result<(), ElectrError> {
        let id = bus.id;
        match self.buses.entry(id) {
            Entry::Vacant(slot) => {
                slot.insert(bus);
                Ok(())
            }
            Entry::Occupied(_) => Err(ElectrError::DuplicateId(format!("bus {id}"))),
        }
    }

    /// Inserts a branch, rejecting duplicate [`BranchId`] values.
    pub fn add_branch(&mut self, branch: Branch) -> Result<(), ElectrError> {
        let id = branch.id;
        match self.branches.entry(id) {
            Entry::Vacant(slot) => {
                slot.insert(branch);
                Ok(())
            }
            Entry::Occupied(_) => Err(ElectrError::DuplicateId(format!("branch {id}"))),
        }
    }

    /// Inserts a generator, rejecting duplicate [`GeneratorId`] values.
    pub fn add_generator(&mut self, generator: Generator) -> Result<(), ElectrError> {
        let id = generator.id;
        match self.generators.entry(id) {
            Entry::Vacant(slot) => {
                slot.insert(generator);
                Ok(())
            }
            Entry::Occupied(_) => Err(ElectrError::DuplicateId(format!("generator {id}"))),
        }
    }

    /// Inserts a load, rejecting duplicate [`LoadId`] values.
    pub fn add_load(&mut self, load: Load) -> Result<(), ElectrError> {
        let id = load.id;
        match self.loads.entry(id) {
            Entry::Vacant(slot) => {
                slot.insert(load);
                Ok(())
            }
            Entry::Occupied(_) => Err(ElectrError::DuplicateId(format!("load {id}"))),
        }
    }

    /// Returns a reference to the bus with `id`, or [`ElectrError::BusNotFound`].
    pub fn bus(&self, id: BusId) -> Result<&Bus, ElectrError> {
        self.buses.get(&id).ok_or(ElectrError::BusNotFound(id))
    }

    /// Returns a reference to the branch with `id`, or [`ElectrError::BranchNotFound`].
    pub fn branch(&self, id: BranchId) -> Result<&Branch, ElectrError> {
        self.branches
            .get(&id)
            .ok_or(ElectrError::BranchNotFound(id))
    }

    /// Computes base impedance `Z_base = V_base_kV^2 / S_base_MVA` in ohms.
    #[must_use]
    pub fn z_base_ohm(&self, base_kv: f64) -> f64 {
        (base_kv * base_kv) / self.base_mva
    }

    /// Computes three-phase base current `I_base = S_base_MVA / (sqrt(3) * V_base_kV)` in kA.
    #[must_use]
    pub fn i_base_ka(&self, base_kv: f64) -> f64 {
        self.base_mva / (3.0_f64.sqrt() * base_kv)
    }

    /// Converts an impedance in ohms at `base_kv` into per-unit on the network MVA base.
    #[must_use]
    pub fn z_to_pu(&self, z_ohm: Complex64, base_kv: f64) -> Complex64 {
        z_ohm / self.z_base_ohm(base_kv)
    }

    /// Converts a per-unit impedance on the network MVA base into ohms at `base_kv`.
    #[must_use]
    pub fn z_to_ohm(&self, z_pu: Complex64, base_kv: f64) -> Complex64 {
        z_pu * self.z_base_ohm(base_kv)
    }

    /// Validates network parameters, references, slack-bus uniqueness, and BFS connectivity.
    pub fn validate(&self) -> Result<(), ElectrError> {
        check_positive(self.base_mva, "base_mva")?;
        check_positive(self.freq_hz, "freq_hz")?;

        let mut slack_id: Option<BusId> = None;
        for (&map_id, bus) in &self.buses {
            if map_id != bus.id {
                return Err(ElectrError::InvalidParameter(format!(
                    "bus map key {map_id} does not match bus id {}",
                    bus.id
                )));
            }
            validate_bus(bus)?;
            if bus.kind == BusKind::Slack {
                if slack_id.is_some() {
                    return Err(ElectrError::MultipleSlackBuses);
                }
                slack_id = Some(bus.id);
            }
        }

        let Some(root) = slack_id else {
            return Err(ElectrError::NoSlackBus);
        };

        let mut adj: BTreeMap<BusId, Vec<BusId>> = BTreeMap::new();
        for (&map_id, branch) in &self.branches {
            if map_id != branch.id {
                return Err(ElectrError::InvalidParameter(format!(
                    "branch map key {map_id} does not match branch id {}",
                    branch.id
                )));
            }
            if !self.buses.contains_key(&branch.from) {
                return Err(ElectrError::BusNotFound(branch.from));
            }
            if !self.buses.contains_key(&branch.to) {
                return Err(ElectrError::BusNotFound(branch.to));
            }
            if branch.from == branch.to {
                return Err(ElectrError::InvalidParameter(format!(
                    "branch {} cannot connect bus {} to itself",
                    branch.id, branch.from
                )));
            }
            validate_branch_kind(&branch.kind)?;
            if branch.in_service {
                adj.entry(branch.from).or_default().push(branch.to);
                adj.entry(branch.to).or_default().push(branch.from);
            }
        }

        for (&map_id, generator) in &self.generators {
            if map_id != generator.id {
                return Err(ElectrError::InvalidParameter(format!(
                    "generator map key {map_id} does not match generator id {}",
                    generator.id
                )));
            }
            if !self.buses.contains_key(&generator.bus) {
                return Err(ElectrError::BusNotFound(generator.bus));
            }
            validate_generator(generator)?;
        }

        for (&map_id, load) in &self.loads {
            if map_id != load.id {
                return Err(ElectrError::InvalidParameter(format!(
                    "load map key {map_id} does not match load id {}",
                    load.id
                )));
            }
            if !self.buses.contains_key(&load.bus) {
                return Err(ElectrError::BusNotFound(load.bus));
            }
            validate_load(load)?;
        }

        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(root);
        queue.push_back(root);

        while let Some(bus_id) = queue.pop_front() {
            if let Some(neighbors) = adj.get(&bus_id) {
                for &neighbor in neighbors {
                    if visited.insert(neighbor) {
                        queue.push_back(neighbor);
                    }
                }
            }
        }

        if visited.len() != self.buses.len() {
            let unreachable: Vec<String> = self
                .buses
                .keys()
                .filter(|id| !visited.contains(id))
                .map(ToString::to_string)
                .collect();
            return Err(ElectrError::DisconnectedNetwork(format!(
                "buses unreachable from slack bus {root}: {}",
                unreachable.join(", ")
            )));
        }

        Ok(())
    }

    /// Serializes this network to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, ElectrError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserializes a network from a JSON string. Call [`PowerNetwork::validate`] to verify
    /// topological and electrical invariants.
    pub fn from_json_str(json: &str) -> Result<Self, ElectrError> {
        Ok(serde_json::from_str(json)?)
    }
}

fn validate_bus(bus: &Bus) -> Result<(), ElectrError> {
    check_positive(bus.base_kv, "bus base_kv")?;
    check_positive(bus.v_mag_pu, "bus v_mag_pu")?;
    check_finite(bus.v_ang_rad, "bus v_ang_rad")?;
    check_positive(bus.v_min_pu, "bus v_min_pu")?;
    check_positive(bus.v_max_pu, "bus v_max_pu")?;
    if bus.v_min_pu > bus.v_max_pu {
        return Err(ElectrError::InvalidParameter(format!(
            "bus {} has v_min_pu ({}) > v_max_pu ({})",
            bus.id, bus.v_min_pu, bus.v_max_pu
        )));
    }
    check_finite(bus.shunt_g_pu, "bus shunt_g_pu")?;
    check_finite(bus.shunt_b_pu, "bus shunt_b_pu")?;
    Ok(())
}

fn validate_branch_kind(kind: &BranchKind) -> Result<(), ElectrError> {
    match kind {
        BranchKind::Line {
            r_pu,
            x_pu,
            b_charging_pu,
            r0_pu,
            x0_pu,
            rating_mva,
        } => {
            check_non_negative(*r_pu, "line r_pu")?;
            check_finite(*x_pu, "line x_pu")?;
            check_non_negative(*b_charging_pu, "line b_charging_pu")?;
            check_non_negative(*r0_pu, "line r0_pu")?;
            check_finite(*x0_pu, "line x0_pu")?;
            check_non_negative(*rating_mva, "line rating_mva")?;
            if r_pu.hypot(*x_pu) <= 0.0 {
                return Err(ElectrError::InvalidParameter(
                    "line positive-sequence impedance must be non-zero".to_owned(),
                ));
            }
        }
        BranchKind::Transformer {
            r_pu,
            x_pu,
            r0_pu,
            x0_pu,
            tap_ratio,
            phase_shift_rad,
            rating_mva,
            vector_group: _,
        } => {
            check_non_negative(*r_pu, "transformer r_pu")?;
            check_finite(*x_pu, "transformer x_pu")?;
            check_non_negative(*r0_pu, "transformer r0_pu")?;
            check_finite(*x0_pu, "transformer x0_pu")?;
            check_positive(*tap_ratio, "transformer tap_ratio")?;
            check_finite(*phase_shift_rad, "transformer phase_shift_rad")?;
            check_non_negative(*rating_mva, "transformer rating_mva")?;
            if r_pu.hypot(*x_pu) <= 0.0 {
                return Err(ElectrError::InvalidParameter(
                    "transformer positive-sequence impedance must be non-zero".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

fn validate_generator(generator: &Generator) -> Result<(), ElectrError> {
    check_finite(generator.p_mw, "generator p_mw")?;
    check_finite(generator.q_mvar, "generator q_mvar")?;
    check_finite(generator.q_min_mvar, "generator q_min_mvar")?;
    check_finite(generator.q_max_mvar, "generator q_max_mvar")?;
    if generator.q_min_mvar > generator.q_max_mvar {
        return Err(ElectrError::InvalidParameter(format!(
            "generator {} has q_min_mvar ({}) > q_max_mvar ({})",
            generator.id, generator.q_min_mvar, generator.q_max_mvar
        )));
    }
    check_positive(generator.v_set_pu, "generator v_set_pu")?;
    check_non_negative(generator.xd_subtransient_pu, "generator xd_subtransient_pu")?;
    check_non_negative(generator.x2_pu, "generator x2_pu")?;
    check_non_negative(generator.x0_pu, "generator x0_pu")?;
    check_non_negative(generator.s_rated_mva, "generator s_rated_mva")?;
    Ok(())
}

fn validate_load(load: &Load) -> Result<(), ElectrError> {
    check_finite(load.p_mw, "load p_mw")?;
    check_finite(load.q_mvar, "load q_mvar")?;
    check_positive(load.diversity_factor, "load diversity_factor")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Branch, BranchKind, Bus, BusKind, Generator, Load, PowerNetwork};
    use crate::complex::Complex64;
    use crate::error::ElectrError;
    use crate::ids::{BranchId, BusId, GeneratorId, LoadId};

    fn sample_network() -> Result<PowerNetwork, ElectrError> {
        let mut net = PowerNetwork::new("Two-Bus MV/LV Feeder", 100.0, 50.0);
        net.add_bus(Bus::new(BusId(1), "Grid Slack", BusKind::Slack, 11.0))?;
        net.add_bus(Bus::new(BusId(2), "MV Bus", BusKind::Pv, 11.0))?;
        net.add_bus(Bus::new(BusId(3), "LV Bus", BusKind::Pq, 0.4))?;

        net.add_branch(Branch {
            id: BranchId(1),
            from: BusId(1),
            to: BusId(2),
            kind: BranchKind::Line {
                r_pu: 0.02,
                x_pu: 0.06,
                b_charging_pu: 0.004,
                r0_pu: 0.06,
                x0_pu: 0.18,
                rating_mva: 10.0,
            },
            in_service: true,
        })?;
        net.add_branch(Branch {
            id: BranchId(2),
            from: BusId(2),
            to: BusId(3),
            kind: BranchKind::Transformer {
                r_pu: 0.01,
                x_pu: 0.05,
                r0_pu: 0.01,
                x0_pu: 0.05,
                tap_ratio: 1.0,
                phase_shift_rad: 0.0,
                rating_mva: 2.0,
                vector_group: "Dyn11".to_owned(),
            },
            in_service: true,
        })?;
        net.add_generator(Generator {
            id: GeneratorId(1),
            bus: BusId(2),
            p_mw: 1.0,
            q_mvar: 0.2,
            q_min_mvar: -0.5,
            q_max_mvar: 0.8,
            v_set_pu: 1.0,
            xd_subtransient_pu: 0.15,
            x2_pu: 0.15,
            x0_pu: 0.08,
            s_rated_mva: 2.5,
        })?;
        net.add_load(Load {
            id: LoadId(1),
            bus: BusId(3),
            p_mw: 0.8,
            q_mvar: 0.4,
            diversity_factor: 0.85,
        })?;
        Ok(net)
    }

    #[test]
    fn per_unit_base_conversions() -> Result<(), ElectrError> {
        let net = sample_network()?;
        let z_base_11kv = net.z_base_ohm(11.0);
        // 11^2 / 100 = 1.21 ohm
        assert!((z_base_11kv - 1.21).abs() < 1e-12);

        let i_base_11kv = net.i_base_ka(11.0);
        let expected_i_base = 100.0 / (3.0_f64.sqrt() * 11.0);
        assert!((i_base_11kv - expected_i_base).abs() < 1e-12);
        // Check S_base = sqrt(3) * V_base * I_base
        assert!((3.0_f64.sqrt() * 11.0 * i_base_11kv - 100.0).abs() < 1e-12);

        let z_ohm = Complex64::new(0.242, 0.484);
        let z_pu = net.z_to_pu(z_ohm, 11.0);
        assert!((z_pu.re - 0.2).abs() < 1e-12);
        assert!((z_pu.im - 0.4).abs() < 1e-12);
        let z_roundtrip = net.z_to_ohm(z_pu, 11.0);
        assert!((z_roundtrip - z_ohm).mag() < 1e-12);

        Ok(())
    }

    #[test]
    fn slack_bus_and_connectivity_validation() -> Result<(), ElectrError> {
        // Missing slack bus
        let mut no_slack = sample_network()?;
        if let Some(bus) = no_slack.buses.get_mut(&BusId(1)) {
            bus.kind = BusKind::Pq;
        }
        assert!(matches!(no_slack.validate(), Err(ElectrError::NoSlackBus)));

        // Multiple slack buses
        let mut multi_slack = sample_network()?;
        if let Some(bus) = multi_slack.buses.get_mut(&BusId(2)) {
            bus.kind = BusKind::Slack;
        }
        assert!(matches!(
            multi_slack.validate(),
            Err(ElectrError::MultipleSlackBuses)
        ));

        // Disconnected island (isolated bus)
        let mut island = sample_network()?;
        island.add_bus(Bus::new(BusId(4), "Island", BusKind::Pq, 0.4))?;
        assert!(matches!(
            island.validate(),
            Err(ElectrError::DisconnectedNetwork(_))
        ));

        // Disconnected via out-of-service branch
        let mut open_branch = sample_network()?;
        if let Some(br) = open_branch.branches.get_mut(&BranchId(2)) {
            br.in_service = false;
        }
        assert!(matches!(
            open_branch.validate(),
            Err(ElectrError::DisconnectedNetwork(_))
        ));

        Ok(())
    }

    #[test]
    fn invalid_references_duplicates_and_parameters_rejected() -> Result<(), ElectrError> {
        let mut net = sample_network()?;
        net.validate()?;

        // Lookup failures
        assert!(matches!(
            net.bus(BusId(99)),
            Err(ElectrError::BusNotFound(BusId(99)))
        ));
        assert!(matches!(
            net.branch(BranchId(99)),
            Err(ElectrError::BranchNotFound(BranchId(99)))
        ));

        // Duplicate bus id
        assert!(matches!(
            net.add_bus(Bus::new(BusId(1), "Dup", BusKind::Pq, 11.0)),
            Err(ElectrError::DuplicateId(_))
        ));

        // Dangling branch reference
        let mut bad_ref = sample_network()?;
        bad_ref.add_branch(Branch {
            id: BranchId(9),
            from: BusId(2),
            to: BusId(42),
            kind: BranchKind::Line {
                r_pu: 0.01,
                x_pu: 0.02,
                b_charging_pu: 0.0,
                r0_pu: 0.03,
                x0_pu: 0.06,
                rating_mva: 5.0,
            },
            in_service: true,
        })?;
        assert!(matches!(
            bad_ref.validate(),
            Err(ElectrError::BusNotFound(BusId(42)))
        ));

        // Non-positive base_mva
        let mut bad_mva = sample_network()?;
        bad_mva.base_mva = 0.0;
        assert!(matches!(
            bad_mva.validate(),
            Err(ElectrError::InvalidParameter(_))
        ));

        // Non-finite impedance
        let mut bad_z = sample_network()?;
        if let Some(br) = bad_z.branches.get_mut(&BranchId(1)) {
            br.kind = BranchKind::Line {
                r_pu: 0.01,
                x_pu: f64::NAN,
                b_charging_pu: 0.0,
                r0_pu: 0.01,
                x0_pu: 0.01,
                rating_mva: 5.0,
            };
        }
        assert!(matches!(
            bad_z.validate(),
            Err(ElectrError::InvalidParameter(_))
        ));

        Ok(())
    }

    #[test]
    fn json_roundtrip_preserves_network_and_validates() -> Result<(), ElectrError> {
        let net = sample_network()?;
        net.validate()?;
        let json = net.to_json()?;
        let decoded = PowerNetwork::from_json_str(&json)?;
        decoded.validate()?;
        assert_eq!(decoded, net);
        Ok(())
    }
}
