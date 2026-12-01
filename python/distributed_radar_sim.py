"""
Distributed Coherent Phased-Array Radar Simulation
-----------------------------------------------------
Models a 12 GHz (Ku-band) bistatic/multistatic coherent radar network built from
picosecond-synchronized COTS phased-array user terminals (e.g., modified LEO
satellite dishes) paired with a synchronized external illuminator.

Key Features in v3:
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
            # Wind gust or tripod shift: 2.0 mm to 8.0 mm mechanical displacement
            shift_vec = rng.uniform(0.002, 0.008, size=3) * rng.choice([-1, 1], size=3)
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
    """Computes coherent bistatic array factor across azimuth angles."""
    az_grid = np.linspace(-15.0, 15.0, 1201)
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
            # True physical path delay using disturbed position
            tau_true = (np.linalg.norm(p_scan - tx_pos) + np.linalg.norm(n["true_pos"] - p_scan)) / C
            # Stored LUT calibration weight computed from surveyed position
            tau_cal = (np.linalg.norm(p_steer - tx_pos) + np.linalg.norm(n["pos"] - p_steer)) / C
            sum_val += np.exp(-1j * 2.0 * np.pi * FC * (tau_true - tau_cal))
        pattern[idx] = sum_val

    mag_db = 20.0 * np.log10(np.abs(pattern) / max(1, len(sector_nodes)) + 1e-12)
    return az_grid, mag_db, len(active_nodes)


def simulate_range_doppler(sector_nodes, use_mems_gating=True):
    """
    Simulates a 64-pulse, 20 MHz LFM chirp coherent processing interval (CPI)
    for a 0.25 m^2 target at 30 km moving at 120 m/s radial velocity.
    """
    bw = 20.0e6            # 20 MHz chirp bandwidth (7.5 m range resolution)
    fs = 25.0e6            # 25 MSPS baseband sampling rate
    t_pulse = 20.0e-6      # 20 us pulse width
    pri = 250.0e-6         # 4 kHz PRF (37.5 km unambiguous range)
    n_pulses = 64          # 64 pulses per dwell (16 ms CPI)
    n_samples = 512        # Fast-time range window around 30 km

    t_fast = np.arange(int(t_pulse * fs)) / fs
    chirp_rate = bw / t_pulse
    ref_chirp = np.exp(1j * np.pi * chirp_rate * (t_fast - t_pulse / 2.0) ** 2)
    ref_fft = np.conj(np.fft.fft(ref_chirp, n=n_samples))

    target_bin = 220       # Target range bin (~30 km)
    target_vel = 115.0     # Target bistatic velocity (m/s)
    fd_target = 2.0 * target_vel / LAMBDA

    active_nodes = [
        n for n in sector_nodes
        if not (use_mems_gating and n["dirty_flag"])
    ]

    # Phase alignment quality factor across active nodes
    coherent_sum_factor = 0.0j
    for n in active_nodes:
        pos_err = np.linalg.norm(n["true_pos"] - n["pos"])
        phase_err = 2.0 * np.pi * (pos_err / LAMBDA)
        coherent_sum_factor += np.exp(1j * phase_err)

    rng = np.random.default_rng(7)
    rd_cube = np.zeros((n_pulses, n_samples), dtype=np.complex128)

    for m in range(n_pulses):
        slow_phase = np.exp(1j * 2.0 * np.pi * fd_target * m * pri)
        echo = np.zeros(n_samples, dtype=np.complex128)
        L = len(ref_chirp)
        if target_bin + L < n_samples:
            echo[target_bin:target_bin + L] = 0.35 * coherent_sum_factor * slow_phase * ref_chirp
        # Uncorrelated receiver thermal noise scales with sqrt(N_active)
        noise = (rng.normal(0, 1.0, n_samples) + 1j * rng.normal(0, 1.0, n_samples)) * np.sqrt(len(active_nodes))
        rx_sig = echo + noise
        # Matched filter pulse compression
        rd_cube[m, :] = np.fft.ifft(np.fft.fft(rx_sig) * ref_fft)

    # Doppler FFT with Hann window
    win = np.hanning(n_pulses)[:, None]
    rd_map = np.fft.fftshift(np.fft.fft(rd_cube * win, axis=0), axes=0)
    rd_db = 20.0 * np.log10(np.abs(rd_map) + 1e-9)
    rd_db -= np.max(rd_db)
    return rd_db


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

    # 1. Azimuth Pattern Comparison
    az, pat_gated, n_clean = compute_azimuth_pattern(sector_set, TARGET_AZ, use_mems_gating=True)
    _, pat_ungated, n_all = compute_azimuth_pattern(sector_set, TARGET_AZ, use_mems_gating=False)

    plt.figure(figsize=(10, 4.8))
    plt.plot(az, pat_gated, label=f"MEMS-Gated Coherent Sum ({n_clean} clean nodes)", linewidth=1.8)
    plt.plot(az, pat_ungated, "--", label=f"Uncalibrated / Ungated ({n_all} nodes, {dirty_count} disturbed)", alpha=0.85)
    plt.axvline(TARGET_AZ, color="gray", linestyle=":", label="Target Azimuth (+5.0 deg)")
    plt.title("12 GHz Distributed Phased Array: Effect of MEMS Accelerometer Gating")
    plt.xlabel("Azimuth Angle (deg)")
    plt.ylabel("Normalized Coherent Gain (dB)")
    plt.ylim(-35, 2)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("beam_pattern_comparison.png", dpi=150)

    # 2. 2D Bistatic Range-Doppler Map Comparison
    rd_clean = simulate_range_doppler(sector_set, use_mems_gating=True)
    rd_dirty = simulate_range_doppler(sector_set, use_mems_gating=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    im0 = axes[0].imshow(rd_clean, aspect="auto", origin="lower", vmin=-45, vmax=0, cmap="viridis")
    axes[0].set_title(f"MEMS-Gated Range-Doppler ({n_clean} Clean Nodes)")
    axes[0].set_xlabel("Range Bin (7.5 m / bin around 30 km)")
    axes[0].set_ylabel("Doppler Bin (64-Pulse CPI)")

    im1 = axes[1].imshow(rd_dirty, aspect="auto", origin="lower", vmin=-45, vmax=0, cmap="viridis")
    axes[1].set_title(f"Uncalibrated Range-Doppler ({dirty_count} Disturbed Nodes Included)")
    axes[1].set_xlabel("Range Bin (7.5 m / bin around 30 km)")

    fig.colorbar(im0, ax=axes.ravel().tolist(), label="Normalized Power (dB)")
    plt.savefig("range_doppler_comparison.png", dpi=150)
    print("[DONE] Saved 'beam_pattern_comparison.png' and 'range_doppler_comparison.png'.")
