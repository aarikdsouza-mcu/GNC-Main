import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from gnc.eskf_navigation import ErrorStateKalmanFilter, SevenSensorSuiteSim
from gnc.mpc_controller import RecedingHorizonMPC
from sim.env import MiniMechazillaEnv


def _get_rpy_deg(R_IB: np.ndarray) -> tuple[float, float, float]:
    euler = Rotation.from_matrix(R_IB).as_euler("xyz", degrees=True)
    return float(euler[0]), float(euler[1]), float(euler[2])


def run_single_episode(run_idx: int, seed: int, disperse: bool = True) -> dict:
    """Runs one headless 6-DoF closed-loop ESKF apogee-to-catch simulation for a given PRNG seed."""
    t_wall0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    sensor_seed = int(rng.integers(0, 2**31 - 1))

    env = MiniMechazillaEnv()
    mpc = RecedingHorizonMPC(env.booster)

    if disperse:
        pos_jitter = rng.normal([0.0, 0.0, 0.0], [0.45, 0.45, 1.50])
        vel_jitter = rng.normal([0.0, 0.0, 0.0], [0.15, 0.15, 0.20])
        att_jitter = rng.normal([0.0, 0.0, 0.0], [0.35, 0.35, 1.00])
    else:
        pos_jitter = np.zeros(3)
        vel_jitter = np.zeros(3)
        att_jitter = np.zeros(3)

    apogee_pos = np.array([35.0, 4.5, 500.0]) + pos_jitter
    apogee_vel = np.array([0.0, 0.0, 0.0]) + vel_jitter
    apogee_euler = [0.5 + float(att_jitter[0]), 3.0 + float(att_jitter[1]), float(att_jitter[2])]

    state = env.reset(pos=apogee_pos, vel=apogee_vel, euler_deg=apogee_euler)
    env.mass_kg = 50.0
    env._sync_mass_properties()
    mujoco.mj_forward(env.model, env.data)
    state = env.get_state()

    dt = float(env.model.opt.timestep)
    sensors = SevenSensorSuiteSim(seed=sensor_seed)
    eskf = ErrorStateKalmanFilter(
        pos0=state["pos"] + rng.normal(0.0, [0.04, 0.04, 0.06]),
        vel0=state["vel"] + rng.normal(0.0, 0.03, 3),
        R_IB0=state["R_IB"],
        g0=env.booster.g0,
    )

    prev_vel_true = state["vel"].copy()
    last_baro_t = -1.0
    last_gnss_t = -1.0
    last_lidar_t = -1.0
    last_flow_t = -1.0
    last_vision_t = -1.0

    p_hover = np.array([0.0, 0.0, 3.540])
    p_seat = np.array([0.0, 0.0, 3.420])
    p_target = p_hover.copy()

    ignition_collar_z = 112.0
    hover_duration_s = 2.0

    powered = False
    ignition_t = None
    arms_triggered = False
    hovering = False
    hover_done = False
    hover_start_t = None
    hover_done_t = None
    captured = False
    capture_time = None
    touchdown_vz = np.nan
    step_idx = 0
    outcome = "TIMEOUT"

    while state["time"] < 45.0:
        t = state["time"]
        pos_true = state["pos"]
        vel_true = state["vel"]
        R_true = state["R_IB"]
        yaw_true = float(np.arctan2(R_true[1, 0], R_true[0, 0]))

        a_I_true = (vel_true - prev_vel_true) / dt if step_idx > 0 else np.zeros(3)
        prev_vel_true = vel_true.copy()
        f_B_true = R_true.T @ (a_I_true - eskf.g_I)
        ign_transient = ignition_t is not None and (t - ignition_t) < 0.15
        imu_meas = sensors.sample_dual_imu(f_B_true, state["omega_B"], dt, ign_transient)
        eskf.predict(imu_meas, dt)

        if (t - last_baro_t) >= 0.01 - 1e-6:
            last_baro_t = t
            eskf.update_baro(sensors.sample_baro(pos_true[2]))

        if (t - last_gnss_t) >= 0.05 - 1e-6:
            last_gnss_t = t
            gnss_meas = sensors.sample_gnss_mag(pos_true, vel_true, yaw_true)
            if gnss_meas is not None:
                eskf.update_gnss_mag(gnss_meas)

        if (t - last_lidar_t) >= 0.01 - 1e-6:
            last_lidar_t = t
            lidar_meas = sensors.sample_lidar(pos_true, vel_true, R_true)
            if lidar_meas is not None:
                eskf.update_lidar(lidar_meas)

        if (t - last_flow_t) >= 0.01 - 1e-6:
            last_flow_t = t
            flow_meas = sensors.sample_optical_flow(pos_true, vel_true)
            if flow_meas is not None:
                eskf.update_optical_flow(flow_meas)

        if (t - last_vision_t) >= 0.02 - 1e-6:
            last_vision_t = t
            vis_meas = sensors.sample_tower_vision(pos_true, yaw_true)
            if vis_meas is not None:
                eskf.update_tower_vision(vis_meas)

        nav_state = eskf.get_nav_state(state)
        cpos_nav = nav_state["collar_pos"]
        vel_nav = nav_state["vel"]
        cpos_true = state["collar_pos"]

        if not powered and cpos_nav[2] <= ignition_collar_z:
            powered = True
            ignition_t = t

        if (
            not arms_triggered
            and abs(cpos_nav[0]) < 0.14
            and abs(cpos_nav[1]) < 0.14
            and 4.16 <= cpos_nav[2] <= 4.35
            and abs(vel_nav[0]) < 0.6
            and abs(vel_nav[1]) < 0.6
        ):
            arms_triggered = True

        if (
            arms_triggered
            and not hovering
            and not hover_done
            and 4.16 <= cpos_nav[2] <= 4.23
            and abs(vel_nav[2]) < 0.45
        ):
            hovering = True
            hover_start_t = t

        if hovering and hover_start_t is not None and (t - hover_start_t) >= hover_duration_s:
            hovering = False
            hover_done = True
            hover_done_t = t
            p_target = p_seat.copy()

        arm_stroke = float(env.data.joint("hinge_left").qpos[0])
        if (
            arms_triggered
            and hover_done
            and not captured
            and arm_stroke >= 0.41
            and hover_done_t is not None
            and (t - hover_done_t) >= 0.25
            and 4.06 <= cpos_nav[2] <= 4.115
            and abs(vel_nav[2]) < 0.45
        ):
            captured = True
            capture_time = t
            touchdown_vz = float(vel_true[2])

        cmd = mpc.solve_landing_accel(
            nav_state,
            p_target=p_target,
            powered=(powered and not captured),
            hover=hovering,
        )

        state = env.step(
            thrust_n=cmd[0],
            delta_x_rad=cmd[1],
            delta_y_rad=cmd[2],
            fin_x_rad=cmd[3],
            fin_y_rad=cmd[4],
            tau_rcs_nm=cmd[5],
            close_arms=arms_triggered,
        )
        step_idx += 1

        if captured and capture_time is not None and (t - capture_time) >= 2.0:
            outcome = "CATCH" if state["collar_pos"][2] > 3.85 else "SLIP"
            break

        if cpos_true[2] < 1.5:
            outcome = "IMPACT"
            break

    nav_final = eskf.get_nav_state(state)
    cpos_final = state["collar_pos"]
    roll, pitch, yaw = _get_rpy_deg(state["R_IB"])
    radial_err_cm = 100.0 * float(np.hypot(cpos_final[0], cpos_final[1]))
    eskf_err_cm = 100.0 * float(np.linalg.norm(nav_final["collar_pos"] - cpos_final))
    rem_prop_kg = float(state["mass_kg"] - env.booster.m_dry)
    wall_s = time.perf_counter() - t_wall0

    return {
        "run_idx": run_idx,
        "seed": seed,
        "success": outcome == "CATCH",
        "outcome": outcome,
        "catch_time_s": float(capture_time) if capture_time is not None else float(state["time"]),
        "collar_x_m": float(cpos_final[0]),
        "collar_y_m": float(cpos_final[1]),
        "collar_z_m": float(cpos_final[2]),
        "radial_err_cm": radial_err_cm,
        "touchdown_vz_mps": float(touchdown_vz),
        "settled_roll_deg": roll,
        "settled_pitch_deg": pitch,
        "settled_yaw_deg": yaw,
        "eskf_err_cm": eskf_err_cm,
        "rem_prop_kg": rem_prop_kg,
        "wall_s": wall_s,
    }


def main():
    parser = argparse.ArgumentParser(description="Multi-Core Monte Carlo PRNG Batch Runner for Mini-Mechazilla.")
    parser.add_argument("--runs", type=int, default=50, help="Number of Monte Carlo runs (default: 50).")
    parser.add_argument("--master-seed", type=int, default=20260419, help="Master PRNG SeedSequence seed.")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4, help="Number of parallel worker processes.")
    parser.add_argument("--no-disperse", action="store_true", help="Disable initial apogee dispersion (sensor PRNG only).")
    args = parser.parse_args()

    seed_seq = np.random.SeedSequence(args.master_seed)
    master_rng = np.random.default_rng(seed_seq)
    run_seeds = [int(s) for s in master_rng.integers(1, 2**31 - 1, size=args.runs)]

    workers = min(args.workers, args.runs)
    disperse = not args.no_disperse

    print(
        f"=== MULTI-CORE MONTE CARLO PRNG CAMPAIGN ({args.runs} RUNS | {workers} CORES | MASTER SEED={args.master_seed}) ===",
        flush=True,
    )

    t0 = time.perf_counter()
    results: list[dict] = []

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_single_episode, idx + 1, seed, disperse): (idx + 1, seed)
            for idx, seed in enumerate(run_seeds)
        }
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            status = "PASS" if res["success"] else res["outcome"]
            print(
                f"[{len(results):2d}/{args.runs:2d}] Run #{res['run_idx']:02d} (seed={res['seed']:10d}) -> "
                f"{status:6s} | t={res['catch_time_s']:5.2f}s | RadialErr={res['radial_err_cm']:4.2f}cm | "
                f"ESKFErr={res['eskf_err_cm']:4.2f}cm | vz={res['touchdown_vz_mps']:+5.2f}m/s | "
                f"Prop={res['rem_prop_kg']:5.2f}kg ({res['wall_s']:.2f}s)",
                flush=True,
            )

    total_wall_s = time.perf_counter() - t0
    results.sort(key=lambda r: r["run_idx"])

    successes = [r for r in results if r["success"]]
    n_ok = len(successes)
    rate_pct = 100.0 * n_ok / max(args.runs, 1)
    sim_cpu_s = sum(r["wall_s"] for r in results)

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"monte_carlo_{args.runs}.csv"
    json_path = out_dir / f"monte_carlo_{args.runs}_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "runs": args.runs,
        "workers": workers,
        "master_seed": args.master_seed,
        "disperse": disperse,
        "catch_success_count": n_ok,
        "catch_success_rate_pct": round(rate_pct, 2),
        "wall_clock_s": round(total_wall_s, 2),
        "effective_speedup": round(sim_cpu_s / max(total_wall_s, 1e-6), 2),
    }

    print("\n=== MONTE CARLO SUMMARY STATISTICS ===", flush=True)
    print(f"Catch Success Rate : {n_ok}/{args.runs} ({rate_pct:.1f}%)", flush=True)
    print(f"Parallel Runtime   : {total_wall_s:.2f}s across {workers} cores ({sim_cpu_s / max(total_wall_s, 1e-6):.2f}x speedup)", flush=True)

    if successes:
        rad = np.array([r["radial_err_cm"] for r in successes])
        eskf_e = np.array([r["eskf_err_cm"] for r in successes])
        vz = np.array([r["touchdown_vz_mps"] for r in successes])
        tilt = np.array([np.hypot(r["settled_roll_deg"], r["settled_pitch_deg"]) for r in successes])
        prop = np.array([r["rem_prop_kg"] for r in successes])
        t_catch = np.array([r["catch_time_s"] for r in successes])

        summary.update({
            "radial_err_cm": {"mean": round(float(rad.mean()), 3), "std": round(float(rad.std()), 3), "p95": round(float(np.percentile(rad, 95)), 3), "max": round(float(rad.max()), 3)},
            "eskf_err_cm": {"mean": round(float(eskf_e.mean()), 3), "std": round(float(eskf_e.std()), 3), "max": round(float(eskf_e.max()), 3)},
            "touchdown_vz_mps": {"mean": round(float(vz.mean()), 3), "std": round(float(vz.std()), 3), "min": round(float(vz.min()), 3)},
            "settled_tilt_deg": {"mean": round(float(tilt.mean()), 4), "max": round(float(tilt.max()), 4)},
            "rem_prop_kg": {"mean": round(float(prop.mean()), 3), "min": round(float(prop.min()), 3), "max": round(float(prop.max()), 3)},
            "catch_time_s": {"mean": round(float(t_catch.mean()), 2), "min": round(float(t_catch.min()), 2), "max": round(float(t_catch.max()), 2)},
        })

        print(f"Radial Miss (cm)   : mean={rad.mean():.2f} | std={rad.std():.2f} | P95={np.percentile(rad, 95):.2f} | max={rad.max():.2f}", flush=True)
        print(f"ESKF Error (cm)    : mean={eskf_e.mean():.2f} | std={eskf_e.std():.2f} | max={eskf_e.max():.2f}", flush=True)
        print(f"Touchdown vz (m/s) : mean={vz.mean():+.2f} | std={vz.std():.2f} | fastest={vz.min():+.2f}", flush=True)
        print(f"Settled Tilt (deg) : mean={tilt.mean():.3f} | max={tilt.max():.3f}", flush=True)
        print(f"Propellant Rem (kg): mean={prop.mean():.2f} | min={prop.min():.2f} | max={prop.max():.2f}", flush=True)
        print(f"Catch Time (s)     : mean={t_catch.mean():.2f} | min={t_catch.min():.2f} | max={t_catch.max():.2f}", flush=True)

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved per-run CSV  : {csv_path}", flush=True)
    print(f"Saved summary JSON : {json_path}", flush=True)


if __name__ == "__main__":
    main()
