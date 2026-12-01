"""
Distributed Coherent Phased-Array Radar Simulation
Models:
1. Synthetic Starlink-style terminal positions (urban/suburban cluster)
2. Directional sector panel pre-sorting & selection
3. Coherent bistatic beam pattern at Ku-band (12 GHz)
4. Mechanical displacement phase errors vs. MEMS accelerometer exclusion gating
"""

import numpy as np


def generate_synthetic_terminals(num_terminals=32, area_radius_m=250.0, seed=42):
    """
    Generate realistic 3D coordinates (x, y, z in meters) for distributed
    phased-array terminals (e.g., rooftop/yard installations in a neighborhood).
    """
    rng = np.random.default_rng(seed)
    # Non-uniform spatial distribution (reduces sparse-array grating lobes)
    radii = area_radius_m * np.sqrt(rng.uniform(0.05, 1.0, num_terminals))
    angles = rng.uniform(0, 2 * np.pi, num_terminals)
    x = radii * np.cos(angles)
    y = radii * np.sin(angles)
    # Rooftop heights between 3 m and 18 m
    z = rng.uniform(3.0, 18.0, num_terminals)
    # Random blockage azimuth sector per terminal (e.g., nearby trees/buildings)
    blocked_az_deg = rng.uniform(-180, 180, num_terminals)
    return np.column_stack((x, y, z)), blocked_az_deg


def pre_sort_sector_sets(positions, blocked_az_deg, sector_centers_deg, max_panels_per_sector=16):
    """
    Pre-sort and select optimal panels for each azimuth sector based on:
    - Line-of-sight clearance (avoiding local blockage)
    - Spatial baseline spread (maximizing angular resolution while keeping clean sidelobes)
    """
    sector_lookup = {}
    for sec_az in sector_centers_deg:
        # Check angular distance from each panel's blocked zone
        az_diff = np.abs((blocked_az_deg - sec_az + 180) % 360 - 180)
        unblocked_indices = np.where(az_diff > 35.0)[0]

        # Score panels by proximity to sector front-line + moderate baseline diversity
        sec_rad = np.deg2rad(sec_az)
        look_vec = np.array([np.cos(sec_rad), np.sin(sec_rad)])
        forward_proj = positions[unblocked_indices, :2] @ look_vec

        # Sort by forward visibility score and select top N panels
        ranked = unblocked_indices[np.argsort(-forward_proj)]
        sector_lookup[sec_az] = ranked[:max_panels_per_sector]
    return sector_lookup


def simulate_coherent_beam(
    positions,
    active_indices,
    target_az_deg=0.0,
    target_el_deg=15.0,
    freq_hz=12.0e9,
    clock_jitter_ps=2.0,
    mech_disp_mm=None,
    accel_threshold_mm=0.5,
    use_accel_gating=True,
    seed=101,
):
    """
    Simulate coherent bistatic array factor across azimuth scan angles,
    comparing ideal phase alignment, unmitigated mechanical displacement,
    and MEMS accelerometer health gating.
    """
    rng = np.random.default_rng(seed)
    c = 299792458.0
    wavelength = c / freq_hz
    k = 2.0 * np.pi / wavelength

    sub_pos = positions[active_indices]
    n_active = len(sub_pos)

    if mech_disp_mm is None:
        mech_disp_mm = np.zeros(n_active)

    # Accelerometer gating: exclude nodes whose displacement exceeds threshold
    if use_accel_gating:
        healthy_mask = mech_disp_mm <= accel_threshold_mm
    else:
        healthy_mask = np.ones(n_active, dtype=bool)

    gated_pos = sub_pos[healthy_mask]
    gated_disp_m = mech_disp_mm[healthy_mask] * 1e-3
    n_used = len(gated_pos)

    if n_used == 0:
        raise ValueError("All panels excluded by accelerometer gating!")

    # Target steering unit vector
    az0 = np.deg2rad(target_az_deg)
    el0 = np.deg2rad(target_el_deg)
    u0 = np.array([np.cos(el0) * np.cos(az0), np.cos(el0) * np.sin(az0), np.sin(el0)])

    # Calibration weights (compensating known static positions at calibration time)
    cal_phases = -k * (gated_pos @ u0)

    # Residual phase errors: White Rabbit clock jitter + uncalibrated mechanical shift
    jitter_sec = rng.normal(0.0, clock_jitter_ps * 1e-12, n_used)
    jitter_phase = 2.0 * np.pi * freq_hz * jitter_sec
    mech_phase_err = k * gated_disp_m * rng.choice([-1.0, 1.0], size=n_used)

    # Sweep azimuth angles around target to evaluate mainlobe gain and peak sidelobe
    scan_az_deg = np.linspace(target_az_deg - 10.0, target_az_deg + 10.0, 2001)
    array_power_db = np.zeros_like(scan_az_deg)

    for idx, az in enumerate(scan_az_deg):
        az_r = np.deg2rad(az)
        u = np.array([np.cos(el0) * np.cos(az_r), np.cos(el0) * np.sin(az_r), np.sin(el0)])
        path_phase = k * (gated_pos @ u) + jitter_phase + mech_phase_err
        total_field = np.sum(np.exp(1j * (path_phase + cal_phases))) / n_active
        array_power_db[idx] = 20.0 * np.log10(np.abs(total_field) + 1e-12)

    mainlobe_idx = np.argmin(np.abs(scan_az_deg - target_az_deg))
    mainlobe_gain_rel_db = array_power_db[mainlobe_idx]

    # Mask out mainlobe (+/- 0.3 deg) to find peak sidelobe level
    sidelobe_mask = np.abs(scan_az_deg - target_az_deg) > 0.3
    peak_sidelobe_db = np.max(array_power_db[sidelobe_mask])

    return {
        "n_assigned": n_active,
        "n_used": n_used,
        "mainlobe_rel_db": round(float(mainlobe_gain_rel_db), 2),
        "peak_sidelobe_db": round(float(peak_sidelobe_db), 2),
        "scan_az_deg": scan_az_deg,
        "pattern_db": array_power_db,
    }


if __name__ == "__main__":
    # 1. Generate synthetic neighborhood of 32 Starlink-like terminals
    positions, blocked_az = generate_synthetic_terminals(num_terminals=32, area_radius_m=250.0)

    # 2. Pre-sort directional sector sets (every 45 degrees)
    sectors = [0, 45, 90, 135, 180, -135, -90, -45]
    sector_sets = pre_sort_sector_sets(positions, blocked_az, sectors, max_panels_per_sector=16)

    target_sector = 0
    active_panels = sector_sets[target_sector]
    print(f"Sector {target_sector} deg pre-selected {len(active_panels)} unblocked panels: {active_panels}")

    # 3. Simulate wind/disturbance: 4 out of 16 panels shift by 4 to 8 mm
    disturbances_mm = np.zeros(len(active_panels))
    disturbances_mm[[2, 5, 11, 14]] = [4.5, 6.2, 5.0, 7.8]

    # Case A: Ideal calibrated state (0 mm shift, 2 ps White Rabbit jitter)
    res_ideal = simulate_coherent_beam(
        positions, active_panels, target_az_deg=0.0, clock_jitter_ps=2.0, mech_disp_mm=None
    )

    # Case B: 4 disturbed panels left active WITHOUT accelerometer gating
    res_unfiltered = simulate_coherent_beam(
        positions,
        active_panels,
        target_az_deg=0.0,
        clock_jitter_ps=2.0,
        mech_disp_mm=disturbances_mm,
        use_accel_gating=False,
    )

    # Case C: 4 disturbed panels automatically excluded WITH accelerometer gating (> 0.5 mm)
    res_gated = simulate_coherent_beam(
        positions,
        active_panels,
        target_az_deg=0.0,
        clock_jitter_ps=2.0,
        mech_disp_mm=disturbances_mm,
        accel_threshold_mm=0.5,
        use_accel_gating=True,
    )

    print("\n--- Ku-Band (12 GHz) Distributed Coherent Beamforming Results ---")
    print(f"1. Ideal Calibrated ({res_ideal['n_used']}/16 panels):   Mainlobe = {res_ideal['mainlobe_rel_db']} dB | Peak Sidelobe = {res_ideal['peak_sidelobe_db']} dB")
    print(f"2. Disturbed, No Gating ({res_unfiltered['n_used']}/16 panels): Mainlobe = {res_unfiltered['mainlobe_rel_db']} dB | Peak Sidelobe = {res_unfiltered['peak_sidelobe_db']} dB")
    print(f"3. Accel-Gated Exclusion ({res_gated['n_used']}/16 panels): Mainlobe = {res_gated['mainlobe_rel_db']} dB | Peak Sidelobe = {res_gated['peak_sidelobe_db']} dB")
