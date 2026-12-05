//! IEC 60909 worked transformer + feeder short-circuit benchmark integration tests.

use electr_core::{
    Branch, BranchId, BranchKind, Bus, BusId, BusKind, Complex64, Generator, GeneratorId,
    PowerNetwork,
};
use electr_fault::{
    FaultError, FaultKind, FaultOptions, VoltageFactorMode, calculate_fault,
    iec60909_dc_thermal_factor, iec60909_kappa,
};
use numr::dtype::DType;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};

fn cpu_client() -> CpuClient {
    let device = CpuDevice::new();
    CpuRuntime::default_client(&device)
}

/// Builds a worked MV/LV industrial radial substation:
/// - Bus 1 (11 kV Slack): External utility grid (`S''_kQ = 2000 MVA`, `X''_Q = 0.05 pu` on 100 MVA)
/// - Branch 1 (1 -> 2): 1000 kVA 11/0.4 kV Dyn11 transformer (`u_kr = 6%`, `u_Rr = 1.2%`)
/// - Bus 2 (0.4 kV): LV Main Switchboard
/// - Branch 2 (2 -> 3): 0.4 kV copper cable feeder (`Z_c = 0.008 + j 0.004 ohm`)
/// - Bus 3 (0.4 kV): LV Sub-Distribution Board
fn worked_transformer_feeder_network() -> Result<(PowerNetwork, Complex64, Complex64), FaultError> {
    let s_base_mva = 100.0;
    let freq_hz = 50.0;
    let mut net = PowerNetwork::new("IEC 60909 Worked Transformer + Feeder", s_base_mva, freq_hz);

    net.add_bus(Bus::new(BusId(1), "HV Utility Grid", BusKind::Slack, 11.0))?;
    net.add_bus(Bus::new(BusId(2), "LV Main Switchboard", BusKind::Pq, 0.4))?;
    net.add_bus(Bus::new(BusId(3), "LV Sub-DB", BusKind::Pq, 0.4))?;

    // Equivalent upstream grid source impedance on 100 MVA base: Z_Q = j 0.05 pu
    let x_grid_pu = 0.05;
    net.add_generator(Generator {
        id: GeneratorId(1),
        bus: BusId(1),
        p_mw: 0.0,
        q_mvar: 0.0,
        q_min_mvar: -100.0,
        q_max_mvar: 100.0,
        v_set_pu: 1.0,
        xd_subtransient_pu: x_grid_pu,
        x2_pu: x_grid_pu,
        x0_pu: x_grid_pu,
        s_rated_mva: s_base_mva,
    })?;

    // 1.0 MVA 11/0.4 kV Dyn11 transformer: u_kr = 0.06, u_Rr = 0.012
    let s_tr_mva = 1.0;
    let scale_tr = s_base_mva / s_tr_mva;
    let r_tr_pu = 0.012 * scale_tr;
    let x_tr_pu = (0.06_f64 * 0.06 - 0.012_f64 * 0.012).sqrt() * scale_tr;
    net.add_branch(Branch {
        id: BranchId(1),
        from: BusId(1),
        to: BusId(2),
        kind: BranchKind::Transformer {
            r_pu: r_tr_pu,
            x_pu: x_tr_pu,
            r0_pu: r_tr_pu,
            x0_pu: x_tr_pu,
            tap_ratio: 1.0,
            phase_shift_rad: 0.0,
            rating_mva: s_tr_mva,
            vector_group: "Dyn11".to_owned(),
        },
        in_service: true,
    })?;

    // 0.4 kV LV feeder cable: Z_c = 0.008 + j 0.004 ohm
    let z_cable_ohm = Complex64::new(0.008, 0.004);
    let z_cable_pu = net.z_to_pu(z_cable_ohm, 0.4);
    net.add_branch(Branch {
        id: BranchId(2),
        from: BusId(2),
        to: BusId(3),
        kind: BranchKind::Line {
            r_pu: z_cable_pu.re,
            x_pu: z_cable_pu.im,
            b_charging_pu: 0.0,
            r0_pu: 3.0 * z_cable_pu.re,
            x0_pu: 3.0 * z_cable_pu.im,
            rating_mva: 0.4,
        },
        in_service: true,
    })?;

    let z_bus2_pu = Complex64::new(0.0, x_grid_pu) + Complex64::new(r_tr_pu, x_tr_pu);
    let z_bus3_pu = z_bus2_pu + z_cable_pu;
    Ok((net, z_bus2_pu, z_bus3_pu))
}

#[test]
fn iec60909_worked_transformer_and_feeder_cmax_cmin_ik_ip_ith() -> Result<(), FaultError> {
    let (net, z_bus2_pu, z_bus3_pu) = worked_transformer_feeder_network()?;
    let client = cpu_client();
    let v_lv_kv = 0.4;
    let duration_s = 1.0;
    let ac_factor_n = 1.0; // Far-from-generator radial utility + transformer + feeder

    for (mode, expected_c) in [
        (VoltageFactorMode::Max, 1.10),
        (VoltageFactorMode::Min, 0.95),
    ] {
        let opts = FaultOptions {
            voltage_factor: mode,
            fault_impedance_ohm: Complex64::ZERO,
            dtype: DType::F64,
        };

        // Evaluate 3-phase fault at LV Sub-DB (Bus 3: Grid + Transformer + Cable Feeder).
        let res =
            calculate_fault::<CpuRuntime>(&client, &net, BusId(3), FaultKind::ThreePhase, &opts)?;
        assert!((res.c_factor - expected_c).abs() < 1e-12);

        // Closed-form IEC 60909 hand calculation in ohms at 0.4 kV.
        let z_k_ohm = net.z_to_ohm(z_bus3_pu, v_lv_kv);
        let ik_exact_ka = expected_c * v_lv_kv / (3.0_f64.sqrt() * z_k_ohm.mag());
        let rx_exact = z_k_ohm.re / z_k_ohm.im;
        let kappa_exact = 1.02 + 0.98 * (-3.0 * rx_exact).exp();
        let ip_exact_ka = kappa_exact * 2.0_f64.sqrt() * ik_exact_ka;
        let ln_km1 = (kappa_exact - 1.0).ln();
        let denom = 2.0 * net.freq_hz * duration_s * ln_km1;
        let m_exact = ((2.0 * denom).exp() - 1.0) / denom;
        let ith_exact_ka = ik_exact_ka * (m_exact + ac_factor_n).sqrt();

        let rel_err_ik = (res.i_k_double_prime_ka - ik_exact_ka).abs() / ik_exact_ka;
        let rel_err_ip = (res.i_p_ka - ip_exact_ka).abs() / ip_exact_ka;
        let ith_computed_ka =
            res.thermal_equivalent_current_ka(net.freq_hz, duration_s, ac_factor_n)?;
        let rel_err_ith = (ith_computed_ka - ith_exact_ka).abs() / ith_exact_ka;

        assert!(
            rel_err_ik < 1e-6,
            "I''_k relative error {rel_err_ik:.3e} >= 1e-6 (computed={:.6}, exact={:.6})",
            res.i_k_double_prime_ka,
            ik_exact_ka
        );
        assert!(
            rel_err_ip < 1e-6,
            "i_p relative error {rel_err_ip:.3e} >= 1e-6 (computed={:.6}, exact={:.6})",
            res.i_p_ka,
            ip_exact_ka
        );
        assert!(
            rel_err_ith < 1e-6,
            "I_th relative error {rel_err_ith:.3e} >= 1e-6 (computed={ith_computed_ka:.6}, exact={ith_exact_ka:.6})"
        );
        assert!((res.kappa() - iec60909_kappa(rx_exact)).abs() < 1e-12);
        assert!(
            (iec60909_dc_thermal_factor(kappa_exact, net.freq_hz, duration_s)? - m_exact).abs()
                < 1e-12
        );

        // Also check LV Main Switchboard (Bus 2: transformer secondary terminals).
        let res_lv_msb =
            calculate_fault::<CpuRuntime>(&client, &net, BusId(2), FaultKind::ThreePhase, &opts)?;
        let z_msb_ohm = net.z_to_ohm(z_bus2_pu, v_lv_kv);
        let ik_msb_exact_ka = expected_c * v_lv_kv / (3.0_f64.sqrt() * z_msb_ohm.mag());
        let rel_err_msb =
            (res_lv_msb.i_k_double_prime_ka - ik_msb_exact_ka).abs() / ik_msb_exact_ka;
        assert!(
            rel_err_msb < 1e-6,
            "LV MSB I''_k relative error {rel_err_msb:.3e} >= 1e-6"
        );
        // Feeder impedance strictly attenuates downstream fault current.
        assert!(res.i_k_double_prime_ka < res_lv_msb.i_k_double_prime_ka);
    }

    Ok(())
}
