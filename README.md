# GNC-Main

A collection of **Guidance, Navigation, and Control (GNC)** physics simulations, trajectory optimization algorithms, state estimators, and reinforcement learning environments built primarily in **MuJoCo** and Python.

---

## Repository Overview

| Project | Description | Key Technologies & Methods |
| :--- | :--- | :--- |
| **`mini-mechazilla-sim/`** | Modular launch, ballistic trajectory, landing, and tower-catch simulation suite with configurable vehicle and mission YAML profiles. | MuJoCo, Monte Carlo analysis, modular GNC architecture |
| **`starship_sim/`** | Full-scale Starship ascent, belly-flop aerodynamics, thrust vector control (TVC), and Mechazilla catch-arm coordination simulation with telemetry HUD. | MuJoCo, TVC & flap control, multi-camera rendering |
| **`MKV_L/`** | Multiple Kill Vehicle / 10 kg DACS (Divert and Attitude Control System) hopper simulation comparing classical GNC with trained RL policies. | MuJoCo (`leap_n2_dacs_10kg.xml`), PPO (`ppo_hopper_model.zip`) |
| **`surveyor_gnc/`** | Half-scale lunar lander terminal descent and powered landing GNC simulation with Monte Carlo dispersion testing. | MuJoCo (`surveyor_halfscale.xml`), Monte Carlo evaluation |
| **`edf_vtol/`** | Electric Ducted Fan (EDF) VTOL vehicle dynamics simulation with mission control logic, custom STL aerodynamics/meshes, and live telemetry UI. | MuJoCo (`duct.stl`), live telemetry UI, blackbox logging |
| **`cybertruck_gnc/`** | Ground-to-air vehicle dynamics, ramp-jump trajectory optimization, and acrobatic attitude control (`cybertruck_1_4.xml` & `roadster_1_5.xml`). | Lossless Convexification (LCvx), MPC, EKF, PID |

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com
cd GNC-Main
```

### 2. Create and activate a virtual environment
* **macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
* **Windows:**
  ```bash
  python -m venv .venv
  .venv\Scripts\activate
  ```

### 3. Install dependencies
```bash
pip install -r mini-mechazilla-sim/requirements.txt
```
*(Depending on the simulation you run, ensure `mujoco`, `numpy`, `scipy`, `pyyaml`, `cvxpy`, and `stable-baselines3` are installed in your environment.)*

---

## Running the Simulations

Ensure your virtual environment (`(.venv)`) is active before running any module:

### 1. Mini-Mechazilla Sim (`mini-mechazilla-sim/`)
```bash
cd mini-mechazilla-sim
python scripts/run_mission.py        # Full end-to-end mission
python scripts/run_launch.py         # Ascent phase
python scripts/run_ballistic.py      # Ballistic phase
python scripts/run_landing.py        # Powered landing & catch
python scripts/run_monte_carlo.py    # Monte Carlo dispersion suite
```

### 2. Starship & Tower Catch (`starship_sim/`)
```bash
cd starship_sim
python gnc_catch_sim.py
```

### 3. MKV-L / DACS Hopper (`MKV_L/`)
```bash
cd MKV_L
python sim.py
```

### 4. Surveyor Lunar Lander (`surveyor_gnc/`)
```bash
cd surveyor_gnc
python run_gnc.py                    # Single GNC run
python run_mc.py                     # Monte Carlo dispersion run
```

### 5. EDF VTOL (`edf_vtol/`)
```bash
cd edf_vtol
python edf_vtol.py
```

### 6. Cybertruck & Roadster GNC (`cybertruck_gnc/`)
```bash
cd cybertruck_gnc
python ramp_lcvx_mpc.py              # Lossless Convexification + MPC ramp jump
python ramp_lcvx_ekf.py              # LCvx with Extended Kalman Filter state estimation
python ramp_mpc_pid.py               # MPC + PID comparison
python trick_1_barrel_roll.py        # Aerial barrel roll controller
python trick_2_ground_pushup_360.py  # Ground pushup 360 maneuver
python monte_carlo_eval.py           # Monte Carlo performance evaluation
```

---

## License

This repository is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
