# orca-hand-real2sim-rl

Calibrated **Dual-Camera & 25-Ray Ultrasonic Sensor Real2Sim** and **Noise-Aware PPO** control for 17-DoF in-hand cube reorientation on the open-source ETH ORCA dexterous robotic hand in MuJoCo.

---

## Overview

Reinforcement learning (RL) policies trained in idealized physics simulators assume exact object pose at 100 Hz and often degrade sharply when exposed to real low-cost sensors. On our physical ORCA right-hand test bench, the cube is observed through **two 30 Hz RGB webcams (Brio 100 with AprilTags)** and a **10 Hz palm-mounted HC-SR04 ultrasonic sensor**, all subject to latency, finger occlusion, surface-angle cutoffs, dead zones, and background wall jumps.

This repository implements the **Sensor Real2Sim** calibration pipeline, real-vs-sim validation gate, and **10M-step × 3-seed PPO** noise-aware training and evaluation benchmark on the **17-DoF In-Hand Cube Reorientation** task (`OrcaHandRightCubeOrientation` / `scene_right_cube_orientation.xml`):

* **Task Objective:** Manipulate a cube inside the 17-DoF ORCA right hand from a random non-solved orientation until its red face normal is within $15^\circ$ of world-up and hold it stationary ($\|\omega\| \le 1.0\text{ rad/s}$, $\|v\| \le 0.1\text{ m/s}$) for 25 consecutive steps ($0.25\text{ s}$ at $100\text{ Hz}$) without dropping it.
* **Sensor Digital Twin:** Calibrated directly from **4,243 synchronized physical bench samples** (10 recordings) collected on the physical ORCA hand (shared team hardware repo: [SEP730-Dexterous-Hand-Simulation](https://github.com/joewukingdom/SEP730-Dexterous-Hand-Simulation)).
* **Locked-Wrist Setup:** To keep the wrist-mounted ultrasonic sensor aligned with the palm, the wrist is locked with a `0.0°` command (which settles naturally under gravity to `~-9.9°` at `kp = 2.0`, matching the physical `-9.6°` neutral angle), and all final PPO policies are trained from scratch.

| Default Scene View (`default_free`) | Oblique Palmar View (`palm_front`) | Overhead Palmar View (`palm_top`) |
| :---: | :---: | :---: |
| ![Default View](assets/cube_reorient_default_cam.png) | ![Palm Front View](assets/cube_reorient_front_cam.png) | ![Palm Top View](assets/cube_reorient_top_cam.png) |

---

## Sensor Real2Sim Pipeline & Validation Gate

Before RL training, we replaced MuJoCo's idealized state and single-ray rangefinder with a calibrated sensor twin (`orca_vla/real2sim_sensors.py`) running at `0.34 ms/step`:

1. **30 Hz Dual-Camera (AprilTag) Twin:** Top and side Brio 100 raycasting for finger occlusion and tag-angle cutoffs ($\le 68^\circ$), weighted depth fusion + rotation averaging, and measured noise (`4.5 mm / 2.5°` bias, `0.4–1.2 mm / 0.7°` jitter, `0.8–4.0%` occlusion bursts).
2. **10 Hz 25-Ray Ultrasonic Twin:** `15°` half-angle cone (`1` central ray + `3` rings × `8` rays) modeling specular surface tilt cutoff ($\le 25^\circ$), `+2.9 mm` range offset, `3.2 mm` quantization, `≤ 22 mm` dead zone, and `1.5%` finger-echo survival.
3. **Outlier Filtering (`70D` Obs):** A **3-tap median filter + 150 mm distance gate** rejects background wall jumps on sensor misses before passing distance + validity features to PPO.

### Real-vs-Sim Validation Gate (6 / 6 PASS)

| Validation Metric | Threshold | Uncalibrated Sim | Calibrated 25-Ray Twin | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Valid-Echo Rate Gap (6 datasets)** | $\le 10$ pp | 20–64 pp | **0.0–5.8 pp** | PASS |
| **Static Distance Bias (Bench / Palm)** | $\le 2.0$ mm | — | **-1.3 mm / +0.53 mm** | PASS |
| **Dynamic Hand Replays (Valid Echoes)** | Close match | — | **18.6–18.9% sim vs. 14.2–15.3% real** | PASS |

---

## Final 10M × 3-Seed PPO Results (DRAC Nibi Cluster)

All final policies were trained from scratch for **10M timesteps × 3 random seeds** (`9` runs total) with a locked wrist (`0.0°` command, joint-map offsets disabled during RL / replay-only) and evaluated over **200 deterministic episodes per seed** (`600` episodes per configuration; full CSV in [`results/rl_real2sim_ablation_10m_3seed_no_offsets.csv`](results/rl_real2sim_ablation_10m_3seed_no_offsets.csv)):

| Sensing Configuration | Obs Dim | Seed 0 | Seed 1 | Seed 2 | Mean Held Success (± SD) | Cube Drop Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ideal Baseline (Clean Eval)** | 68D | 50.0% | 20.0% | 84.0% | **51.3 ± 32.0%** | 1.0% |
| **Ideal Policy → Real Camera Noise (Cross-Eval)** | 68D | 37.5% | 2.0% | 73.0% | **37.5 ± 35.5%** | **11.7%** *(11.7×)* |
| **Noise-Aware Camera-Only (Retrained)** | 68D | 58.5% | 0.0% | 42.0% | **33.5 ± 30.2%** | 2.0% |
| **Noise-Aware Camera + Ultrasonic (Retrained)** | **70D** | **47.5%** | **51.0%** | **42.0%** | **46.8 ± 4.5%** *(49.8% latched)* | **1.2%** *(-90%)* |

**Key Findings (Simulation):**
* **Ideal policies break under real sensor noise:** Cross-evaluating the ideal policy under calibrated camera noise drops success from `51.3%` to `37.5%` and increases cube drops **11.7×** (`1.0% → 11.7%`).
* **Camera-only retraining is unstable across seeds:** Drops fall to `2.0%`, but Seed 1 collapses to `0.0%` (`30.2 pp` SD).
* **Adding ultrasonic proximity (`70D`) stabilizes training and safety:** It is the **only** configuration where all `3/3` seeds converged (`42.0%–51.0%`), cutting cross-seed SD nearly **7×** (`35.5 pp → 4.5 pp`) and cutting noisy cube drops by **90%** (`11.7% → 1.2%`).
* **Scope Note:** These results are validated in MuJoCo under bench-calibrated sensor noise; live closed-loop physical-hand deployment remains future work.

---

## Repository Structure

```text
orca-hand-real2sim-rl/
├── orca_vla/
│   ├── real2sim_sensors.py                         # Calibrated dual-camera AprilTag & 25-ray ultrasonic wrappers
│   ├── actions.py                                  # 17-DoF ORCA relative joint-target & synergy wrappers
│   ├── observations.py                             # Observation builders (RL & exploratory VLA)
│   ├── cameras.py                                  # Offscreen MuJoCo RGB camera renderer
│   └── __init__.py
├── scripts/
│   ├── train_rl_reorient.py                        # Multi-core RL trainer (PPO, SAC, TD3) with Real2Sim flags
│   ├── evaluate_rl_reorient.py                     # 200-episode deterministic evaluation & cross-evaluation
│   ├── slurm_drac_rl_benchmark.sh                  # Slurm job array for 10M x 3-seed runs on DRAC Nibi
│   ├── record_nibi_real2sim_rollouts.py            # Top + side rollout video/GIF recorder for trained policies
│   ├── benchmark_cube_reorient.py                  # Earlier exploratory pi0 / RL benchmark suite
│   └── run_cube_reorient.py                        # Single-episode closed-loop rollout runner
├── results/
│   ├── rl_real2sim_ablation_10m_3seed_no_offsets.csv # Final 10M x 3-seed PPO benchmark CSV (report & slides)
│   ├── rl_real2sim_ablation_10m_3seed.csv          # Earlier 10M x 3-seed ablation CSV
│   ├── rl_reorient_benchmark.csv                   # Earlier free-wrist PPO / SAC / TD3 comparison
│   └── cube_reorient_metrics.csv                   # Earlier exploratory pi0 GPU latency & ablation metrics
├── docs/
│   ├── REAL2SIM_SENSOR_CALIBRATION.md              # Sensor calibration, 25-ray cone & validation gate notes
│   ├── DRAC_CLUSTER_GUIDE.md                       # DRAC Nibi Slurm training instructions
│   ├── ARCHITECTURE.md                             # Wrapper & control architecture documentation
│   └── BENCHMARKS.md                               # Experimental protocol & earlier exploratory benchmarks
├── tests/
│   ├── test_real2sim_sensors.py                    # Unit tests for 25-ray ultrasonic, dead zone, 30 Hz camera hold
│   ├── test_action_adapter.py                      # Unit tests for 17-DoF joint bounds & relative actions
│   ├── test_observations.py                        # Unit tests for observation formatting & rendering
│   └── test_hybrid_reorient.py                     # Integration test for 17-DoF reorientation & 25-step hold
└── pyproject.toml
```

---

## Installation & Quickstart

### 1. Clone and Install

```bash
git clone https://github.com/gulserenfedakar/orca-hand-real2sim-rl.git
cd orca-hand-real2sim-rl
export ORCA_SIM_ROOT=/path/to/orca-hand-simulation
pip install -e .
```

### 2. Run Unit & Integration Tests

```bash
pytest -v
```

### 3. Train & Evaluate Noise-Aware PPO Policies

```bash
# Train 70D Camera + 25-Ray Ultrasonic PPO (locked wrist, from scratch)
python scripts/train_rl_reorient.py --algo ppo --timesteps 10000000 --seed 0 --lock-wrist --real2sim-noise --use-ultrasonic

# Evaluate over 200 deterministic episodes
python scripts/evaluate_rl_reorient.py --episodes 200
```

For multi-seed cluster runs on DRAC Nibi, see [`scripts/slurm_drac_rl_benchmark.sh`](scripts/slurm_drac_rl_benchmark.sh) and [`docs/DRAC_CLUSTER_GUIDE.md`](docs/DRAC_CLUSTER_GUIDE.md).

---

## Note on Earlier Exploratory Work ($\pi_0$ VLA & Multi-Algorithm RL)

Earlier in the project, we also explored integrating Physical Intelligence's $\pi_0$ Vision-Language-Action (VLA) model (`scripts/run_cube_reorient.py`, `scripts/benchmark_cube_reorient.py`) and compared free-wrist `PPO`, `SAC`, and `TD3` baselines (`results/rl_reorient_benchmark.csv`). Because 3B-parameter VLA inference (`~287–303 ms/chunk`, `~3.3–3.5 Hz` on an RTX 4070 Laptop GPU) was too slow for 100 Hz contact-rich in-hand control, we kept VLA integration as future work and focused our final experiments on calibrated Sensor Real2Sim + noise-aware PPO. Those exploratory scripts and logs remain in the repository for reference.

---

## Documentation

* [Real2Sim Sensor Calibration & Validation (`docs/REAL2SIM_SENSOR_CALIBRATION.md`)](docs/REAL2SIM_SENSOR_CALIBRATION.md)
* [DRAC Nibi Cluster RL Training Guide (`docs/DRAC_CLUSTER_GUIDE.md`)](docs/DRAC_CLUSTER_GUIDE.md)
* [System Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
* [Benchmark Protocol & Exploratory Analysis (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md)

## License

Released under the [MIT License](LICENSE).
