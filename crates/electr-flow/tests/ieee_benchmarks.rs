//! IEEE / textbook worked AC power flow benchmark integration tests.

use electr_core::{
    Branch, BranchId, BranchKind, Bus, BusId, BusKind, Complex64, Generator, GeneratorId, Load,
    LoadId, PowerNetwork,
};
use electr_flow::{FlowError, PowerFlowOptions, solve_newton_raphson};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

fn cpu_client() -> CpuClient {
    let device = CpuDevice::new();
    CpuRuntime::default_client(&device)
}

fn line_branch(id: u32, from: u32, to: u32, r: f64, x: f64, b_charging: f64) -> Branch {
    Branch {
        id: BranchId(id),
        from: BusId(from),
        to: BusId(to),
        kind: BranchKind::Line {
            r_pu: r,
            x_pu: x,
            b_charging_pu: b_charging,
            r0_pu: 3.0 * r,
            x0_pu: 3.0 * x,
            rating_mva: 200.0,
        },
        in_service: true,
    }
}

/// Constructs the classic Stagg & El-Abiad (1968) 5-bus benchmark network (100 MVA base).
fn stagg_el_abiad_five_bus_network() -> Result<PowerNetwork, FlowError> {
    let mut net = PowerNetwork::new("Stagg & El-Abiad 5-Bus Benchmark", 100.0, 60.0);

    let mut bus1 = Bus::new(BusId(1), "North Slack", BusKind::Slack, 138.0);
    bus1.v_mag_pu = 1.06;
    net.add_bus(bus1)?;
    net.add_bus(Bus::new(BusId(2), "South Gen", BusKind::Pq, 138.0))?;
    net.add_bus(Bus::new(BusId(3), "Lake", BusKind::Pq, 138.0))?;
    net.add_bus(Bus::new(BusId(4), "Main", BusKind::Pq, 138.0))?;
    net.add_bus(Bus::new(BusId(5), "Elm", BusKind::Pq, 138.0))?;

    net.add_branch(line_branch(1, 1, 2, 0.02, 0.06, 0.06))?;
    net.add_branch(line_branch(2, 1, 3, 0.08, 0.24, 0.05))?;
    net.add_branch(line_branch(3, 2, 3, 0.06, 0.18, 0.04))?;
    net.add_branch(line_branch(4, 2, 4, 0.06, 0.18, 0.04))?;
    net.add_branch(line_branch(5, 2, 5, 0.04, 0.12, 0.03))?;
    net.add_branch(line_branch(6, 3, 4, 0.01, 0.03, 0.02))?;
    net.add_branch(line_branch(7, 4, 5, 0.08, 0.24, 0.05))?;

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

#[test]
fn ieee_stagg_el_abiad_5_bus_convergence_voltages_and_i2r_balance() -> Result<(), FlowError> {
    let net = stagg_el_abiad_five_bus_network()?;
    let client = cpu_client();
    let opts = PowerFlowOptions {
        max_iterations: 20,
        tolerance_pu: 1e-11,
        enforce_q_limits: true,
    };

    let res = solve_newton_raphson::<CpuRuntime>(&client, &net, DType::F64, &opts)?;

    // 1. Quadratic Newton-Raphson convergence in < 10 iterations with mismatch < 1e-9 pu.
    assert!(res.converged);
    assert!(
        res.iterations < 10,
        "expected < 10 iterations, took {}",
        res.iterations
    );
    assert!(
        res.max_mismatch_pu < 1e-9,
        "expected mismatch < 1e-9 pu, got {:.3e}",
        res.max_mismatch_pu
    );

    // 2. Bus voltage magnitudes and phase angles match published Stagg & El-Abiad solution.
    let expected_v_pu = [1.060000, 1.047438, 1.024175, 1.023566, 1.017937];
    let expected_deg = [0.0, -2.8064, -4.9970, -5.3291, -6.1503];
    assert_eq!(res.buses.len(), 5);
    for (bus, (&v_exp, &deg_exp)) in res
        .buses
        .iter()
        .zip(expected_v_pu.iter().zip(expected_deg.iter()))
    {
        assert!(
            (bus.v_mag_pu - v_exp).abs() < 1e-5,
            "bus {} |V| = {:.6} != {:.6} pu",
            bus.bus_id,
            bus.v_mag_pu,
            v_exp
        );
        assert!(
            (bus.v_ang_rad.to_degrees() - deg_exp).abs() < 1e-3,
            "bus {} angle = {:.4} deg != {:.4} deg",
            bus.bus_id,
            bus.v_ang_rad.to_degrees(),
            deg_exp
        );
    }

    // 3. Independently compute sum(|I_series|^2 * R) across all 7 branches from solved bus phasors.
    let mut v_phasor = std::collections::BTreeMap::new();
    for bus in &res.buses {
        v_phasor.insert(
            bus.bus_id,
            Complex64::from_polar(bus.v_mag_pu, bus.v_ang_rad),
        );
    }

    let mut total_i2r_loss_pu = 0.0_f64;
    for branch in net.branches.values() {
        let v_from = v_phasor
            .get(&branch.from)
            .copied()
            .ok_or(electr_core::ElectrError::BusNotFound(branch.from))?;
        let v_to = v_phasor
            .get(&branch.to)
            .copied()
            .ok_or(electr_core::ElectrError::BusNotFound(branch.to))?;
        if let BranchKind::Line { r_pu, x_pu, .. } = branch.kind {
            let z_series = Complex64::new(r_pu, x_pu);
            let i_series = (v_from - v_to) / z_series;
            total_i2r_loss_pu += i_series.norm_sq() * r_pu;
        }
    }

    let reported_loss_pu = res.total_loss_mw / net.base_mva;
    assert!(
        (reported_loss_pu - total_i2r_loss_pu).abs() < 1e-8,
        "reported loss {reported_loss_pu:.10} pu != I^2 R loss {total_i2r_loss_pu:.10} pu"
    );

    // 4. Total generation = total load + total I^2 R line losses to < 1e-8 pu.
    let total_gen_pu = (res.slack_p_mw + 40.0) / net.base_mva;
    let total_load_pu: f64 = net
        .loads
        .values()
        .map(|l| (l.p_mw * l.diversity_factor) / net.base_mva)
        .sum();
    let balance_err_pu = (total_gen_pu - (total_load_pu + total_i2r_loss_pu)).abs();
    assert!(
        balance_err_pu < 1e-8,
        "active power balance error {balance_err_pu:.3e} pu (gen={total_gen_pu:.8}, load={total_load_pu:.8}, i2r={total_i2r_loss_pu:.8})"
    );

    Ok(())
}
