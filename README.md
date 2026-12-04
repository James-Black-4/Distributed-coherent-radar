# Distributed Coherent Phased-Array Radar

**Author:** James Black (Independent RF & Signal Processing Researcher | Alumnus, Moscow Institute of Physics and Technology (MIPT))  
**Preprint:** `Distributed_Coherent_Radar_Preprint.pdf` (`distributed_coherent_radar_preprint.tex`)

## Overview

Converting mass-produced monolithic Ku-band LEO satellite user terminals into a coherent multistatic radar network offers a transformative, low-cost approach to wide-area aerospace surveillance.
However, achieving coherent multi-node beamforming at 12 GHz ($`\lambda \approx 25\text{ mm}`$) presents two fundamental
physical bottlenecks:

1.  **Array Geometry & Mechanical Instability:** Commercial terminals are deployed in non-uniform, ad-hoc geometries and are exposed to wind loading, thermal expansion, and mounting vibrations.
    Uncompensated mechanical displacements exceeding ($`\lambda \approx 2.5\text{ mm}`$) or phase errors degrade main-beam gain and raise grating lobes.

2.  **Sub-Picosecond Time & Phase Synchronization:** Standard commercial terminals rely on standalone L1 GNSS receivers (such as the STMicroelectronics `STA8089FG`) whose 1PPS timing outputs exhibit $`\sim 4\text{--}10\text{ ns}`$ RMS quantization and atmospheric jitter. While sufficient for TDMA satellite communications, nanosecond-level timing uncertainty causes complete phase decorrelation across spatially separated radar nodes, preventing coherent pulse integration across a  $`250\,\mu\text{s}`$ Pulse Repetition Interval (PRI) and $`16\text{ ms}`$ Coherent Processing Interval (CPI).

This project solves both challenges through a modular, low-complexity architecture combining ****offline calibration with node health gating****, ****multi-source picosecond clock disciplining****, and ****synchronized multistatic illumination and signal processing****.

## Current Project Stage: Step 2 (In Progress)

-   **Step 1 (Completed):** System-level multistatic radar architecture, directional sector grouping, MEMS accelerometer health gating, and 2D Range-Doppler LFM beamforming simulations.

-   ***Step 2 (Current Focus):*** Hardware-level clock-tree modification and **1**--**5 ps distributed time/phase synchronization** across the $`250\,\mu\text{s}`$ PRI to $`16\text{ ms}`$ CPI radar coherence window. We are finalizing the technical specification and preparing the Step 2 preprint and Python Kalman phase-combiner simulations.

-   ***Step 3 (Planned):*** External target illumination source architecture, waveform design, and centralized multistatic detection, tracking, and clutter-suppression.

## Project Roadmap

### Step 1: Multistatic Radar Architecture & MEMS Accelerometer Health Gating (Completed)

***Abstract & Results Overview***

The initial phase adapts commercial Ku-band phased arrays for multistatic radar via a three-stage control loop using offline calibration, pre-sorted directional sector look-up tables (`Sector 0..M`), and 3-axis MEMS accelerometer health gating to filter out displaced or tilted terminals. For detailed technical specifications and preprint documentation, see Zenodo. Associated 64-pulse 20 MHz LFM chirp simulation scripts are located in the `python/` directory.

### Step 2: 1--5 ps Distributed Time & Phase Synchronization Architecture (Current Stage)

This phase introduces a hybrid clock-disciplining architecture replacing standard 1PPS paths to achieve sub-picosecond synchronization across the radar coherence window, combining local SC-cut OCXOs, `LTC6953` EZSync dividers, and an Information Kalman Filter framework.
Full preprint and simulation specifications are in preparation.

### Step 3: External Target Illumination Source & Multistatic Analysis Algorithms (Planned)

Focuses on external synchronized illuminators, direct-path interference (DPI) cancellation, clutter suppression, and multi-target tracking.

## Repository Contents

- `python/`   - Python source code
  - `distributed_radar_sim_overall_perf.py` — Python overall system performance simulation.
  - `requirements.txt` — Python dependencies.
  - `LICENSE` — MIT License.
- `articles/` - Technical preprints
  - `Distributed_Coherent_Radar_Preprint.pdf`  — step 1. Multistatic Radar Architecture & MEMS Accelerometer Health Gating. Compiled two-column technical preprint ready for Zenodo / GitHub publication.
  - `Distributed_Tyme_Phase_Sync_Preprint.pdf` — step 2. 1--5 ps Distributed Time & Phase Synchronization Architecture. / GitHub publication.

Each Python script is an independent application. Run the application using a command like this:
```bash
python distributed_radar_sim.py
```
## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Simulation
```bash
distributed_radar_sim_overall_perf.py
```

On first run, the script generates a sample `nodes_positions.csv` file parameterized by realistic LEO broadband terminal densities (`rural`, `suburban`, or `urban_fringe`), computes directional sector sets, simulates a 64-pulse $20\text{ MHz}$ LFM chirp dwell, and outputs comparative azimuth beam patterns and 2D Range-Doppler maps.

---

## Citation

If you build upon this architecture or simulation code, please cite:

```bibtex
@misc{black2026distributed,
  author       = {Black, James},
  title        = {Low-Complexity Coherent Multistatic Radar via Picosecond-Synchronized Commercial Phased-Array Terminals and Accelerometer Health Gating},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24718820},
  url          = {https://doi.org/10.5281/zenodo.24718819}
}
```
