# Distributed Coherent Phased-Array Radar Simulation

**Author:** James Black (Independent RF & Signal Processing Researcher | Alumnus, Moscow Institute of Physics and Technology (MIPT))  
**Preprint:** `Distributed_Coherent_Radar_Preprint.pdf` (`distributed_coherent_radar_preprint.tex`)

---

## Overview

This repository provides a proof-of-concept simulation and technical specification for converting mass-produced monolithic phased-array terminals (such as Ku-band LEO satellite user terminals) into a **coherent multistatic radar network** illuminated by a synchronized external transmitter.

Rather than relying on continuous real-time pilot-tone tracking or complex 3D backprojection across every node, the architecture uses a low-complexity **three-stage control loop**:

1. **Scheduled Offline Calibration:** Periodic calibration sweeps measure static cable delays, RF front-end phase offsets, and temperature slopes using the picosecond-synchronized illuminator.
2. **Pre-Sorted Directional Sector Sets:** Nodes are pre-grouped into sector look-up tables (`Sector 0..M`) based on unobstructed line-of-sight visibility and sparse baseline geometry to suppress grating lobes.
3. **MEMS Accelerometer Health Gating:** Each terminal carries an inexpensive 3-axis MEMS accelerometer. Any mechanical displacement exceeding $\lambda / 10$ ($\approx 2.5\text{ mm}$ at $12\text{ GHz}$) or tilt shift $> 0.05^\circ$ immediately flags the node (`g_i = 0`), excluding it from coherent summation until the next scheduled calibration window.

---

## Repository Contents

* `Distributed_Coherent_Radar_Preprint.pdf` — Compiled two-column technical preprint ready for Zenodo / GitHub publication.
* `distributed_coherent_radar_preprint.tex` — Complete LaTeX source file.
* `distributed_radar_sim_beamforming.py`  — Python simulation modeling Ku-band ($12\text{ GHz}$) distributed coherent beamforming, 2D Range-Doppler LFM chirp processing, and MEMS accelerometer disturbance gating. Beamforming resuts.
* `distributed_radar_sim_doppler.py`      — Python bistatic doppler simulation.
* `distributed_radar_sim_overall_perf.py` — Python overall system performance simulation.
* `requirements.txt` — Python dependencies.
* `LICENSE` — MIT License.

Each Python script is an independent application. Run the application using a command like this
```bash
 python distributed_radar_sim_beamforming.py
```
---

## Mathematical Formulation

For an external illuminator at _r_<sub>tx</sub> and _N_ picosecond-synchronized receivers at _r_<sub>rx,i</sub>, the bistatic propagation delay for a target at $\mathbf{p} = (x, y, z)$ is:

$$\tau_i(\mathbf{p}) = \frac{\|\mathbf{p} - \mathbf{r}_{\text{tx}}\| + \|\mathbf{r}_{\text{rx},i} - \mathbf{p}\|}{c}$$

The central fusion processor reconstructs the coherent multistatic signal via:

$$S_{\text{total}}(\mathbf{p}) = \sum_{i=1}^{N} g_i \, w_i(\mathbf{p}) \, s_i\big(t + \tau_i(\mathbf{p})\big) \, e^{+j \left(2\pi f_c \tau_i(\mathbf{p}) + \Delta\phi_{\text{cal},i}\right)}$$

where $g_i \in \{0, 1\}$ is the real-time MEMS accelerometer health gate and $\Delta\phi_{\text{cal},i}$ is the stored calibration phase offset.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Simulation
```bash
python distributed_radar_sim_overall_perf.py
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
