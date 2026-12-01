"""
Distributed Coherent Multistatic Phased-Array Radar Simulation (v2)
==================================================================
Models a 12 GHz (Ku-band) distributed phased-array radar network using
picosecond-synchronized COTS terminals (modified Starlink-class dishes)
paired with an external synchronized illuminator.

New in v2:
1. Custom CSV coordinate loader (loads user node positions or generates a sample CSV)
2. Real-world Starlink Gateway / Ground-Station reference coordinates (e.g., Netherlands/EU cluster)
3. Bistatic Range-Doppler Map generation (2D matched-filter + Doppler FFT processing)
4. Directional sector pre-sorting & MEMS accelerometer disturbance exclusion
"""

import csv
import os
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. SYSTEM & WAVEFORM PARAMETERS (12 GHz Ku-Band)
# ==============================================================================
C = 299_792_458.0              # Speed of light (m/s)
FC = 12.0e9                    # Carrier frequency: 12 GHz (Ku-band)
LAMBDA = C / FC                # Wavelength (~25.0 mm)

# Bistatic LFM Chirp & Dwell Parameters
BANDWIDTH = 20.0e6             # 20 MHz chirp bandwidth -> ~7.5 m bistatic range resolution
PULSE_WIDTH = 20.0e-6          # 20 us pulse duration
PRF = 2000.0                   # 2 kHz Pulse Repetition Frequency
PRI = 1.0 / PRF                # 500 us PRI
N_PULSES = 64                  # 64 pulses per coherent dwell (CPI = 32 ms)
FS = 40.0e6                    # Complex baseband sampling rate (40 MSPS)

# ==============================================================================
# 2. PUBLIC GATEWAY REFERENCE COORDINATES & CSV NODE LOADER
# ==============================================================================
# Publicly documented European Starlink Gateway / PoP cluster coordinates (Lat, Lon)
# Useful as external illuminator reference sites or regional baseline anchors
PUBLIC_STARLINK_GATEWAYS = {
    "Kollum_NL": (53.2810, 6.1510),       # Noord-Nederland / Kollum area, NL
    "Eemshaven_NL": (53.4386, 6.8355),    # Eemshaven / Groningen, NL
    "Usingen_DE": (50.3340, 8.5320),      # Usingen teleport, Germany
    "Gravelines_FR": (50.9860, 2.1280),   # Gravelines, France
    "Wherwell_UK": (51.1680, -1.4380),    # Hampshire, UK
}

def latlon_to_local_enu(lat, lon, ref_lat, ref_lon):
    """Convert (lat, lon) in degrees to local East-North meters relative to reference."""
    r_earth = 6_371_000.0
    x_east = np.radians(lon - ref_lon) * r_earth * np.cos(np.radians(ref_lat))
    y_north = np.radians(lat - ref_lat) * r_earth
    return x_east, y_north

def generate_sample_nodes_csv(filepath="nodes_positions.csv", n_nodes=32, area_size=300.0, seed=42):
    """Generate a sample CSV file of distributed terminal positions (ENU meters + obstruction)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-area_size / 2, area_size / 2, size=n_nodes)
    y = rng.uniform(-area_size / 2, area_size / 2, size=n_nodes)
    z = rng.uniform(0.0, 18.0, size=n_nodes)  # Rooftop / mast height variation (0-18 m)
    # Assign a realistic azimuth sector visibility window per dish (e.g., roof ridge blockage)
    vis_az_min = rng.uniform(-180.0, -30.0, size=n_nodes)
    vis_az_max = rng.uniform(30.0, 180.0, size=n_nodes)

    with open(filepath, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "x_east_m", "y_north_m", "z_up_m", "vis_az_min_deg", "vis_az_max_deg"])
        for i in range(n_nodes):
            writer.writerow([
                f"NODE_{i:02d}",
                round(float(x[i]), 4),
                round(float(y[i]), 4),
                round(float(z[i]), 4),
                round(float(vis_az_min[i]), 1),
                round(float(vis_az_max[i]), 1),
            ])
    return filepath

def load_nodes_from_csv(filepath):
    """Load distributed terminal positions and visibility masks from a CSV file."""
    nodes = []
    with open(filepath, mode="r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nodes.append({
                "id": row["node_id"],
                "pos": np.array([
                    float(row["x_east_m"]),
                    float(row["y_north_m"]),
                    float(row["z_up_m"]),
                ]),
                "vis_az_min": float(row["vis_az_min_deg"]),
                "vis_az_max": float(row["vis_az_max_deg"]),
            })
    return nodes

# ==============================================================================
# 3. SECTOR PRE-SORTING & MEMS ACCELEROMETER HEALTH GATING
# ==============================================================================
def build_sector_lookup_table(nodes, sector_centers_deg, max_nodes_per_sector=24):
    """
    Pre-sort dishes into directional look-up sets based on line-of-sight visibility
    and geometric baseline spread (favoring peripheral nodes for sharp angular resolution).
    """
    positions = np.array([n["pos"] for n in nodes])
    centroid = np.mean(positions, axis=0)
    baseline_radii = np.linalg.norm(positions[:, :2] - centroid[:2], axis=1)

    sector_lut = {}
    for az_deg in sector_centers_deg:
        eligible = []
        for idx, node in enumerate(nodes):
            if node["vis_az_min"] <= az_deg <= node["vis_az_max"]:
                eligible.append(idx)
        # Sort eligible nodes by radial distance from centroid (descending) for wide baseline
        eligible.sort(key=lambda i: baseline_radii[i], reverse=True)
        sector_lut[az_deg] = eligible[:max_nodes_per_sector]
    return sector_lut

def evaluate_accelerometer_health(nodes, seed=99, shift_threshold_mm=1.0):
    """
    Simulate 3-axis MEMS accelerometer disturbance monitoring.
    Returns boolean mask of 'CLEAN' nodes (True = valid, False = DIRTY / excluded).
    """
    rng = np.random.default_rng(seed)
    n = len(nodes)
    # Most nodes have tiny thermal/micro-vibration (<0.2 mm); 4 nodes experience wind/mast sway (3-8 mm)
    displacements_mm = rng.uniform(0.02, 0.25, size=n)
    disturbed_indices = rng.choice(n, size=min(4, n), replace=False)
    displacements_mm[disturbed_indices] = rng.uniform(3.0, 8.5, size=len(disturbed_indices))

    clean_mask = displacements_mm <= shift_threshold_mm
    return clean_mask, displacements_mm

# ==============================================================================
# 4. BISTATIC RANGE-DOPPLER SIMULATION & COHERENT COMBINING
# ==============================================================================
def simulate_bistatic_range_doppler(
    nodes,
    active_indices,
    tx_pos,
    targets,
    displacements_mm,
    apply_accel_gating=True,
    snr_per_node_db=-5.0,
    seed=123,
):
    """
    Simulate coherent bistatic reception across active distributed nodes, apply
    pre-calibrated phase/delay alignment, and generate a 2D Range-Doppler Map.
    """
    rng = np.random.default_rng(seed)

    # Number of fast-time samples per PRI window (covering up to ~45 km bistatic range)
    max_range_m = 45_000.0
    n_fast = int(np.ceil((max_range_m / C) * FS))
    t_fast = np.arange(n_fast) / FS

    # Reference LFM Chirp waveform
    n_chirp = int(np.round(PULSE_WIDTH * FS))
    t_chirp = np.arange(n_chirp) / FS - PULSE_WIDTH / 2.0
    chirp_rate = BANDWIDTH / PULSE_WIDTH
    ref_chirp = np.exp(1j * np.pi * chirp_rate * (t_chirp ** 2))
    # Matched filter in frequency domain
    n_fft_fast = 1 << int(np.ceil(np.log2(n_fast + n_chirp)))
    H_mf = np.conj(np.fft.fft(ref_chirp, n=n_fft_fast))

    # Accumulator for coherent baseband I/Q cube: (N_PULSES, n_fast)
    coherent_cube = np.zeros((N_PULSES, n_fast), dtype=np.complex128)
    slow_time = np.arange(N_PULSES) * PRI

    # Noise scaling
    noise_sigma = 10.0 ** (-snr_per_node_db / 20.0) / np.sqrt(2.0)

    # Steering / focus point (nominal center of target surveillance cell for phase calibration)
    cal_ref_point = targets[0]["pos"]

    used_count = 0
    for idx in active_indices:
        # Accelerometer health gate
        if apply_accel_gating and displacements_mm[idx] > 1.0:
            continue
        used_count += 1

        rx_pos = nodes[idx]["pos"]
        # Uncalibrated mechanical displacement error (if not excluded, creates phase error)
        mech_err_m = (displacements_mm[idx] * 1e-3) if not apply_accel_gating else 0.0
        phase_err_rad = (2.0 * np.pi / LAMBDA) * mech_err_m

        # Pre-calibrated phase alignment weight toward surveillance sector
        r_tx_cal = np.linalg.norm(cal_ref_point - tx_pos)
        r_rx_cal = np.linalg.norm(rx_pos - cal_ref_point)
        tau_cal = (r_tx_cal + r_rx_cal) / C
        cal_phase_weight = np.exp(+1j * 2.0 * np.pi * FC * tau_cal)

        node_cube = (
            rng.standard_normal((N_PULSES, n_fast))
            + 1j * rng.standard_normal((N_PULSES, n_fast))
        ) * noise_sigma

        for tgt in targets:
            t_pos = tgt["pos"]
            t_vel = tgt["vel"]
            rcs_amp = tgt["amp"]

            # Unit vectors for bistatic Doppler calculation
            u_tx = (t_pos - tx_pos) / np.linalg.norm(t_pos - tx_pos)
            u_rx = (t_pos - rx_pos) / np.linalg.norm(t_pos - rx_pos)
            # Bistatic radial velocity: projection of target velocity onto (u_tx + u_rx)
            v_bistatic = np.dot(t_vel, u_tx + u_rx)
            f_doppler = -v_bistatic / LAMBDA

            # Bistatic range & delay
            r_bistatic = np.linalg.norm(t_pos - tx_pos) + np.linalg.norm(rx_pos - t_pos)
            tau_tgt = r_bistatic / C
            sample_delay = int(np.round(tau_tgt * FS))

            if 0 <= sample_delay < (n_fast - n_chirp):
                carrier_phase = np.exp(-1j * 2.0 * np.pi * FC * tau_tgt + 1j * phase_err_rad)
                for m in range(N_PULSES):
                    doppler_phase = np.exp(1j * 2.0 * np.pi * f_doppler * slow_time[m])
                    node_cube[m, sample_delay : sample_delay + n_chirp] += (
                        rcs_amp * carrier_phase * doppler_phase * ref_chirp
                    )

        # Apply pre-calibrated phase alignment and sum coherently
        coherent_cube += node_cube * cal_phase_weight

    # Fast-time pulse compression (matched filtering)
    compressed = np.zeros((N_PULSES, n_fast), dtype=np.complex128)
    for m in range(N_PULSES):
        S_f = np.fft.fft(coherent_cube[m], n=n_fft_fast)
        y_t = np.fft.ifft(S_f * H_mf)
        compressed[m] = y_t[:n_fast]

    # Slow-time Doppler FFT with Hann window
    window = np.hanning(N_PULSES)[:, None]
    rd_map = np.fft.fftshift(np.fft.fft(compressed * window, axis=0), axes=0)
    rd_db = 20.0 * np.log10(np.abs(rd_map) + 1e-12)
    rd_db -= np.max(rd_db)  # Normalize peak to 0 dB

    range_axis_km = (t_fast * C) / 1000.0
    doppler_freqs = np.fft.fftshift(np.fft.fftfreq(N_PULSES, d=PRI))
    vel_axis_ms = -doppler_freqs * LAMBDA / 2.0  # Equivalent monostatic-scaled radial velocity

    return rd_db, range_axis_km, vel_axis_ms, used_count

# ==============================================================================
# 5. MAIN EXECUTION & VISUALIZATION
# ==============================================================================
def main():
    # Step A: Load or generate custom node coordinates CSV
    csv_path = "nodes_positions.csv"
    if not os.path.exists(csv_path):
        generate_sample_nodes_csv(csv_path, n_nodes=32, area_size=300.0)
    nodes = load_nodes_from_csv(csv_path)

    # Step B: Use public Starlink Gateway coordinates (Kollum NL vs Eemshaven NL)
    # to place an external synchronized illuminator baseline
    ref_lat, ref_lon = PUBLIC_STARLINK_GATEWAYS["Kollum_NL"]
    gw_lat, gw_lon = PUBLIC_STARLINK_GATEWAYS["Eemshaven_NL"]
    gw_east, gw_north = latlon_to_local_enu(gw_lat, gw_lon, ref_lat, ref_lon)
    # Scale/place external synchronized illuminator 8 km away along the gateway bearing
    gw_bearing = np.arctan2(gw_east, gw_north)
    tx_pos = np.array([8000.0 * np.sin(gw_bearing), 8000.0 * np.cos(gw_bearing), 35.0])

    # Step C: Pre-sort nodes into directional sector lookup sets
    sectors = [-90.0, -45.0, 0.0, 45.0, 90.0]
    sector_lut = build_sector_lookup_table(nodes, sectors, max_nodes_per_sector=24)
    active_sector_deg = 0.0
    active_indices = sector_lut[active_sector_deg]

    # Step D: MEMS Accelerometer health gating
    clean_mask, displacements_mm = evaluate_accelerometer_health(nodes)

    # Define two airborne targets in the 0-deg sector (bistatic range ~22 km and ~31 km)
    targets = [
        {
            "name": "Target A (0.25 m2 UAV @ ~22 km bistatic)",
            "pos": np.array([150.0, 14_500.0, 450.0]),
            "vel": np.array([0.0, -35.0, 0.0]),   # Inbound at 35 m/s
            "amp": 1.0,
        },
        {
            "name": "Target B (0.25 m2 Fast Aircraft @ ~31 km bistatic)",
            "pos": np.array([-300.0, 23_500.0, 1200.0]),
            "vel": np.array([15.0, 65.0, 0.0]),   # Outbound at ~65 m/s
            "amp": 0.75,
        },
    ]

    # Run Range-Doppler simulation WITH accelerometer exclusion vs WITHOUT exclusion
    rd_clean, r_km, v_ms, n_clean = simulate_bistatic_range_doppler(
        nodes, active_indices, tx_pos, targets, displacements_mm, apply_accel_gating=True
    )
    rd_dirty, _, _, n_all = simulate_bistatic_range_doppler(
        nodes, active_indices, tx_pos, targets, displacements_mm, apply_accel_gating=False
    )

    print(f"Loaded {len(nodes)} nodes from '{csv_path}'.")
    print(f"Gateway anchor bearing (Kollum -> Eemshaven NL): {np.degrees(gw_bearing):.1f} deg")
    print(f"Sector {active_sector_deg} deg pre-sorted nodes: {n_all} | Clean after MEMS gate: {n_clean}")

    # Step E: Plot Array Layout + Bistatic Range-Doppler Maps
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Subplot 1: Array Topology & Health Status
    pos_all = np.array([n["pos"] for n in nodes])
    axes[0].scatter(pos_all[:, 0], pos_all[:, 1], c="lightgray", s=45, label="Inactive Sector Nodes")
    for idx in active_indices:
        color = "#1f77b4" if clean_mask[idx] else "#d62728"
        marker = "o" if clean_mask[idx] else "X"
        lbl = "Active Clean Node" if (clean_mask[idx] and idx == active_indices[0]) else (
              "Excluded (MEMS > 1 mm)" if (not clean_mask[idx]) else None)
        axes[0].scatter(pos_all[idx, 0], pos_all[idx, 1], c=color, marker=marker, s=75, label=lbl)
    axes[0].set_title(f"Distributed Array Layout (Sector {active_sector_deg}°)")
    axes[0].set_xlabel("East (m)")
    axes[0].set_ylabel("North (m)")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=8)

    # Subplot 2: Bistatic Range-Doppler Map WITH MEMS Gating
    im1 = axes[1].imshow(
        rd_clean,
        aspect="auto",
        origin="lower",
        extent=[r_km[0], r_km[-1], v_ms[0], v_ms[-1]],
        vmin=-45,
        vmax=0,
        cmap="viridis",
    )
    axes[1].set_title(f"Range-Doppler Map (MEMS Gating ON: {n_clean} nodes)")
    axes[1].set_xlabel("Bistatic Range (km)")
    axes[1].set_ylabel("Radial Velocity (m/s)")
    axes[1].set_xlim(15, 38)
    fig.colorbar(im1, ax=axes[1], label="Normalized Power (dB)")

    # Subplot 3: Bistatic Range-Doppler Map WITHOUT MEMS Gating
    im2 = axes[2].imshow(
        rd_dirty,
        aspect="auto",
        origin="lower",
        extent=[r_km[0], r_km[-1], v_ms[0], v_ms[-1]],
        vmin=-45,
        vmax=0,
        cmap="viridis",
    )
    axes[2].set_title(f"Range-Doppler Map (MEMS Gating OFF: {n_all} nodes)")
    axes[2].set_xlabel("Bistatic Range (km)")
    axes[2].set_ylabel("Radial Velocity (m/s)")
    axes[2].set_xlim(15, 38)
    fig.colorbar(im2, ax=axes[2], label="Normalized Power (dB)")

    plt.tight_layout()
    plt.savefig("bistatic_range_doppler_simulation.png", dpi=180)
    print("Saved visualization to 'bistatic_range_doppler_simulation.png'.")

if __name__ == "__main__":
    main()
