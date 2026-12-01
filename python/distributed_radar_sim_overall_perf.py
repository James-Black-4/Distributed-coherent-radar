"""
Distributed Coherent Phased-Array Radar Simulation (v5)
-----------------------------------------------------
Models a 12 GHz (Ku-band) bistatic/multistatic coherent radar network built from
picosecond-synchronized COTS phased-array user terminals (e.g., modified LEO
satellite dishes) paired with a synchronized external illuminator.

Fixes & Improvements in v5:
1. Empirical Terminal Density Modeling: Parameterized using late-2026 global LEO
   constellation adoption data (~13.6 million active subscribers worldwide across
   155+ markets), allowing realistic terminal spatial densities by environment
   ('rural', 'suburban', 'urban').
2. Custom CSV Coordinate Loader ('nodes_positions.csv'): Automatically generates
   or loads local East-North-Up (ENU) node coordinates and visibility masks.
3. Three-Stage Control Loop Simulation:
   - Stage 1: Scheduled offline phase/delay calibration lookup table (LUT).
   - Stage 2: Pre-sorted directional sector gating.
   - Stage 3: 3-axis MEMS accelerometer health gating (excludes nodes with
     mechanical displacement > 0.5 mm until next calibration).
4. 2D Bistatic Range-Doppler Processing: 64-pulse, 20 MHz LFM chirp dwell with
   matched-filter pulse compression and Hann-windowed Doppler FFT.
5. Unambiguous Physical Axes: Uses a 10 kHz PRF (unambiguous velocity +/- 62.5 m/s
   at 12 GHz) with physical Range (km) and Radial Velocity (m/s) axes zoomed
   directly onto the target window (29.5 - 30.5 km, +10 to +45 m/s).
6. Calibrated Unclipped SNR: Scales single-node echo power so the MEMS-gated
   target peaks around ~19 dB SNR while the ungated disturbed array drops by
   ~3.7-6 dB, avoiding colorbar saturation.
7. 1D Doppler Profile Slice: Plots a direct 1D Doppler cut through the 30.0 km
   target range bin to compare peak SNR and noise floor quantitatively.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# 1. CONSTANTS & EMPIRICAL CONSTELLATION DENSITY PARAMETERS (2026 BENCHMARKS)
# ==============================================================================
C = 299_792_458.0          # Speed of light (m/s)
FC = 12.0e9                # Carrier frequency: 12 GHz Ku-band (lambda = 25 mm)
LAMBDA = C / FC

# Empirical 2026 LEO Broadband Deployment Benchmarks:
# ~13.6M active user terminals globally across ~155 countries/markets.
# Typical active terminal densities within a ~15-20 km hexagonal service cell:
DENSITY_PROFILES_PER_KM2 = {
    "rural": 1.5,          # ~1-2 terminals/km^2 (sparse agricultural/remote)
    "suburban": 8.0,       # ~5-12 terminals/km^2 (residential neighborhoods)
    "urban_fringe": 20.0,  # ~15-30 terminals/km^2 (dense rooftops/enterprises)
}

SECTOR_AREA_KM2 = 4.0      # 2 km x 2 km local tactical sector
DEPLOYMENT_MODE = "suburban"
CSV_FILENAME = "nodes_positions.csv"


# ==============================================================================
# 2. CSV TERMINAL GENERATOR & LOADER
# ==============================================================================
def generate_or_load_nodes(filename=CSV_FILENAME, mode=DEPLOYMENT_MODE, seed=42):
    """
    Loads terminal coordinates from CSV if present; otherwise generates a
    realistic spatial distribution matching empirical terminal density.
    """
    if not os.path.exists(filename):
        rng = np.random.default_rng(seed)
        density = DENSITY_PROFILES_PER_KM2.get(mode, 8.0)
        num_nodes = max(8, int(round(density * SECTOR_AREA_KM2)))

        with open(filename, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "node_id", "x_east_m", "y_north_m", "z_up_m",
                "vis_az_min_deg", "vis_az_max_deg", "density_zone"
            ])
            for i in range(num_nodes):
                x = rng.uniform(-1000.0, 1000.0)
                y = rng.uniform(-1000.0, 1000.0)
                z = rng.uniform(5.0, 25.0)  # Rooftop / mast height
                # Random building/terrain azimuth visibility window
                center_vis = rng.uniform(-30.0, 30.0)
                span_vis = rng.uniform(70.0, 130.0)
                az_min = round(center_vis - span_vis / 2.0, 1)
                az_max = round(center_vis + span_vis / 2.0, 1)
                writer.writerow([
                    f"TERM_{i+1:03d}", round(x, 2), round(y, 2), round(z, 2),
                    az_min, az_max, mode
                ])
        print(f"[INFO] Generated '{filename}' with {num_nodes} terminals ({mode}: {density} nodes/km^2).")
    else:
        print(f"[INFO] Loaded existing terminal coordinates from '{filename}'.")

    nodes = []
    with open(filename, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nodes.append({
                "id": row["node_id"],
                "pos": np.array([
                    float(row["x_east_m"]),
                    float(row["y_north_m"]),
                    float(row["z_up_m"])
                ]),
                "az_min": float(row["vis_az_min_deg"]),
                "az_max": float(row["vis_az_max_deg"]),
            })
    return nodes


# ==============================================================================
# 3. THREE-STAGE CONTROL LOOP: CALIBRATION, SECTOR SORTING & MEMS GATING
# ==============================================================================
def select_sector_nodes(nodes, target_az_deg):
    """Stage 2: Pre-sorted directional sector set selection."""
    return [
        n for n in nodes
        if n["az_min"] <= target_az_deg <= n["az_max"]
    ]


def simulate_mems_disturbances(sector_nodes, disturbed_fraction=0.25, threshold_mm=0.5, seed=99):
    """
    Stage 3: Simulates wind/mechanical shifts on a fraction of nodes and applies
    3-axis MEMS accelerometer gating (DIRTY flag if displacement > threshold_mm).
    """
    rng = np.random.default_rng(seed)
    n_total = len(sector_nodes)
    n_disturbed = max(1, int(round(n_total * disturbed_fraction)))
    disturbed_indices = set(rng.choice(n_total, size=n_disturbed, replace=False))

    for idx, node in enumerate(sector_nodes):
        if idx in disturbed_indices:
            # Wind gust or tripod shift: 3.0 mm to 9.0 mm mechanical displacement
            shift_vec = rng.uniform(0.003, 0.009, size=3) * rng.choice([-1, 1], size=3)
            disp_mm = np.linalg.norm(shift_vec) * 1000.0
        else:
            # Normal thermal/micro-vibration noise: < 0.15 mm
            shift_vec = rng.normal(0.0, 0.00005, size=3)
            disp_mm = np.linalg.norm(shift_vec) * 1000.0

        node["true_pos"] = node["pos"] + shift_vec
        node["mems_disp_mm"] = disp_mm
        node["dirty_flag"] = disp_mm > threshold_mm

    return sector_nodes


# ==============================================================================
# 4. AZIMUTH BEAM PATTERN & 2D BISTATIC RANGE-DOPPLER SIMULATION
# ==============================================================================
def compute_azimuth_pattern(sector_nodes, target_az_deg, target_range_m=30_000.0, use_mems_gating=True):
    """Computes Output Array SNR Gain (dB) across a zoomed main-lobe grid."""
    az_grid = np.linspace(target_az_deg - 0.015, target_az_deg + 0.015, 2001)
    tx_pos = np.array([-15_000.0, -20_000.0, 50.0])  # Synchronized illuminator

    # Nominal steering target position
    steer_rad = np.deg2rad(target_az_deg)
    p_steer = np.array([
        target_range_m * np.sin(steer_rad),
        target_range_m * np.cos(steer_rad),
        1000.0
    ])

    active_nodes = [
        n for n in sector_nodes
        if not (use_mems_gating and n["dirty_flag"])
    ]
    n_act = max(1, len(active_nodes))

    pattern = np.zeros_like(az_grid, dtype=np.complex128)
    for idx, az in enumerate(az_grid):
        rad = np.deg2rad(az)
        p_scan = np.array([
            target_range_m * np.sin(rad),
            target_range_m * np.cos(rad),
            1000.0
        ])
        sum_val = 0.0j
        for n in active_nodes:
            tau_true = (np.linalg.norm(p_scan - tx_pos) + np.linalg.norm(n["true_pos"] - p_scan)) / C
            tau_cal = (np.linalg.norm(p_steer - tx_pos) + np.linalg.norm(n["pos"] - p_steer)) / C
            sum_val += np.exp(-1j * 2.0 * np.pi * FC * (tau_true - tau_cal))
        pattern[idx] = sum_val

    snr_gain_db = 10.0 * np.log10((np.abs(pattern) ** 2) / n_act + 1e-12)
    return az_grid, snr_gain_db, len(active_nodes)


def simulate_range_doppler(sector_nodes, target_az_deg=5.0, target_range_m=30_000.0, use_mems_gating=True):
    """
    Simulates a 64-pulse, 20 MHz LFM chirp CPI with 10 kHz PRF (unambiguous
    radial velocity +/- 62.5 m/s at 12 GHz) and calibrated unclipped SNR.
    """
    bw = 20.0e6             # 20 MHz chirp bandwidth (7.5 m range resolution)
    fs = 20.0e6             # The Nyquist minimum is 20 MSPS baseband sample rate (7.5 m / bin)
    # 10 us pulse width (L = 200 samples)
    # Waveform & Compression Performance :   Time-Bandwidth Product (B * Tp) = 200 (ideal for compression)
    #                                        Compressed Pulse Width: 50 ns ( 7.5 m range resolution)
    #                                        Chirp Slope: 2 MHz/us
    # Range & Timing Constraints :  Minimum Detection Range (Blind Zone): 1.5 km
    # Doppler & Velocity Behavior (at 12 GHz) :  Wavelength: 2.5 cm (0.025 m)
    #                                            Unambiguous Velocity (with a 10 kHz PRF): ±62.5 m/s
    t_pulse = 10.0e-6       # 10 us pulse width (L = 200 samples)
    prf = 10_000.0          # 10 kHz PRF -> v_unamb = +/- 62.5 m/s at 12 GHz
    pri = 1.0 / prf         # Pulse repetition interval 100 us
    n_pulses = 64           # 64 pulses per dwell (6.4 ms CPI)
    n_samples = 512         # 3.84 km fast-time range window centered at 30.0 km

    dr = C / (2.0 * fs)     # 7.495 m per range bin
    range_start_m = target_range_m - (n_samples // 2) * dr
    range_axis_km = (range_start_m + np.arange(n_samples) * dr) / 1000.0

    v_unamb = LAMBDA * prf / 4.0  # +/- 62.46 m/s
    vel_axis_ms = np.linspace(-v_unamb, v_unamb, n_pulses, endpoint=False)

    t_fast = np.arange(int(t_pulse * fs)) / fs
    chirp_rate = bw / t_pulse
    ref_chirp = np.exp(1j * np.pi * chirp_rate * (t_fast - t_pulse / 2.0) ** 2)
    ref_fft = np.conj(np.fft.fft(ref_chirp, n=n_samples))

    target_bin = n_samples // 2  # Exactly 30.00 km target range
    target_vel = 28.0            # +28.0 m/s taget radial velocity (well inside +/- 62.5 m/s)
    fd_target = 2.0 * target_vel / LAMBDA

    # Transmitter position
    tx_pos = np.array([-15_000.0, -20_000.0, 50.0])
    steer_rad = np.deg2rad(target_az_deg)
    p_target = np.array([
        target_range_m * np.sin(steer_rad),
        target_range_m * np.cos(steer_rad),
        1000.0
    ])

    active_nodes = [
        n for n in sector_nodes
        if not (use_mems_gating and n["dirty_flag"])
    ]
    n_act = max(1, len(active_nodes))

    # Exact bistatic path projection phase alignment across active nodes
    coherent_sum_factor = 0.0j
    for n in active_nodes:
        tau_true = (np.linalg.norm(p_target - tx_pos) + np.linalg.norm(n["true_pos"] - p_target)) / C
        tau_cal = (np.linalg.norm(p_target - tx_pos) + np.linalg.norm(n["pos"] - p_target)) / C
        coherent_sum_factor += np.exp(-1j * 2.0 * np.pi * FC * (tau_true - tau_cal))

    # Calibrated single-node amplitude so coherent 15-node peak sits at ~19 dB SNR
    single_node_amp = 0.022
    rng = np.random.default_rng(7)
    rd_cube = np.zeros((n_pulses, n_samples), dtype=np.complex128)
    L = len(ref_chirp)

    for m in range(n_pulses):
        slow_phase = np.exp(1j * 2.0 * np.pi * fd_target * m * pri)
        echo = np.zeros(n_samples, dtype=np.complex128)
        if target_bin + L < n_samples:
            echo[target_bin:target_bin + L] = single_node_amp * coherent_sum_factor * slow_phase * ref_chirp
        # Uncorrelated receiver thermal noise scales with sqrt(N_active)
        noise = (rng.normal(0, 1.0, n_samples) + 1j * rng.normal(0, 1.0, n_samples)) * np.sqrt(n_act / 2.0)
        # Matched filter pulse compression
        rd_cube[m, :] = np.fft.ifft(np.fft.fft(echo + noise) * ref_fft)

    # Doppler FFT with Hann window
    win = np.hanning(n_pulses)[:, None]
    rd_map = np.fft.fftshift(np.fft.fft(rd_cube * win, axis=0), axes=0)
    rd_power = np.abs(rd_map) ** 2
    noise_floor = np.median(rd_power)
    rd_snr_db = 10.0 * np.log10(rd_power / (noise_floor + 1e-18) + 1e-12)
    peak_snr_db = float(np.max(rd_snr_db))
    doppler_cut_db = rd_snr_db[:, target_bin]

    return range_axis_km, vel_axis_ms, rd_snr_db, doppler_cut_db, peak_snr_db


# ==============================================================================
# 5. MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    all_nodes = generate_or_load_nodes()
    TARGET_AZ = 5.0  # Look direction: +5 deg azimuth

    sector_set = select_sector_nodes(all_nodes, TARGET_AZ)
    sector_set = simulate_mems_disturbances(sector_set, disturbed_fraction=0.25, threshold_mm=0.5)

    dirty_count = sum(1 for n in sector_set if n["dirty_flag"])
    print(f"[INFO] Sector (+{TARGET_AZ} deg) contains {len(sector_set)} terminals; "
          f"{dirty_count} flagged DIRTY by MEMS accelerometer (>0.5 mm shift).")

    # 1. Azimuth Beam Pattern Comparison
    az, pat_gated, n_clean = compute_azimuth_pattern(sector_set, TARGET_AZ, use_mems_gating=True)
    _, pat_ungated, n_all = compute_azimuth_pattern(sector_set, TARGET_AZ, use_mems_gating=False)

    plt.figure(figsize=(10, 4.6))
    plt.plot(az, pat_gated, label=f"MEMS-Gated Coherent Sum ({n_clean} clean nodes, peak={np.max(pat_gated):.2f} dB)", linewidth=1.8)
    plt.plot(az, pat_ungated, "--", label=f"Ungated / Disturbed ({n_all} nodes, peak={np.max(pat_ungated):.2f} dB)", alpha=0.85)
    plt.axvline(TARGET_AZ, color="gray", linestyle=":", label="Target Azimuth (+5.000 deg)")
    plt.title("12 GHz Distributed Phased Array: Output Array SNR Gain (Main-Lobe Zoom)")
    plt.xlabel("Azimuth Angle (deg)")
    plt.ylabel("Output Array SNR Gain (dB)")
    plt.ylim(-15, 16)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("beam_pattern_comparison.png", dpi=150)

    # 2. Zoomed 2D Bistatic Range-Doppler Maps + 1D Doppler Profile Slice
    r_km, v_ms, rd_clean, cut_clean, peak_clean = simulate_range_doppler(sector_set, TARGET_AZ, use_mems_gating=True)
    _, _, rd_dirty, cut_dirty, peak_dirty = simulate_range_doppler(sector_set, TARGET_AZ, use_mems_gating=False)

    print(f"[RESULT] Range-Doppler Target Peak SNR: MEMS-Gated = {peak_clean:.2f} dB vs. "
          f"Ungated = {peak_dirty:.2f} dB (Net Gain = +{peak_clean - peak_dirty:.2f} dB)")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout='constrained')
    extent = [r_km[0], r_km[-1], v_ms[0], v_ms[-1]]

    im0 = axes[0].imshow(rd_clean, aspect="auto", origin="lower", extent=extent, vmin=0, vmax=25, cmap="viridis")
    axes[0].set_xlim(29.5, 30.5)
    axes[0].set_ylim(10.0, 45.0)
    axes[0].set_title(f"MEMS-Gated ({n_clean} Clean Nodes)\nPeak SNR = {peak_clean:.1f} dB")
    axes[0].set_xlabel("Bistatic Range (km)")
    axes[0].set_ylabel("Radial Velocity (m/s)")

    im1 = axes[1].imshow(rd_dirty, aspect="auto", origin="lower", extent=extent, vmin=0, vmax=25, cmap="viridis")
    axes[1].set_xlim(29.5, 30.5)
    axes[1].set_ylim(10.0, 45.0)
    axes[1].set_title(f"Ungated ({dirty_count} Disturbed Nodes)\nPeak SNR = {peak_dirty:.1f} dB")
    axes[1].set_xlabel("Bistatic Range (km)")

    fig.colorbar(im0, ax=axes[:2].ravel().tolist(), label="SNR Above Noise Floor (dB)")

    axes[2].plot(v_ms, cut_clean, label=f"MEMS-Gated ({peak_clean:.1f} dB)", linewidth=1.8)
    axes[2].plot(v_ms, cut_dirty, "--", label=f"Ungated ({peak_dirty:.1f} dB)", alpha=0.85)
    axes[2].axvline(28.0, color="gray", linestyle=":", label="True Target (+28.0 m/s)")
    axes[2].set_xlim(10.0, 45.0)
    axes[2].set_ylim(-5, 25)
    axes[2].set_title("1D Doppler Slice at 30.0 km Range Bin")
    axes[2].set_xlabel("Radial Velocity (m/s)")
    axes[2].set_ylabel("SNR Above Noise Floor (dB)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    #plt.tight_layout()
    plt.savefig("range_doppler_comparison.png", dpi=150)
    print("[DONE] Saved 'beam_pattern_comparison.png' and 'range_doppler_comparison.png'.")
