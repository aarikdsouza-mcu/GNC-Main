from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import time
import numpy as np
import mujoco
import ramp_lcvx_ekf as sim

N_TRIALS = 24
MAX_WORKERS = os.cpu_count() or 4

def run_single_trial(trial_idx: int) -> dict:
    seed = 1000 + trial_idx * 37
    sim.reset_simulation(seed=seed)
    td_x, td_g, r_pct, f_pct, ekf_err_cm = 0.0, 0.0, 100.0, 100.0, 0.0

    while sim.data.time < 11.5:
        dt = sim.model.opt.timestep
        sim.step_count += 1
        total_mass = sim.DRY_MASS + sim.m_rear + sim.m_front
        sim.model.body_mass[1] = total_mass - np.sum(sim.model.body_mass[2:])

        true_pos = sim.data.qpos[:3].copy()
        true_quat = sim.data.qpos[3:7].copy()
        true_vel = sim.data.qvel[:3].copy()
        true_omega = sim.data.qvel[3:6].copy()
        true_euler = sim.quat_to_euler(true_quat)

        acc_world = (true_vel - sim.prev_vel_world) / dt + np.array([0.0, 0.0, sim.G0])
        sim.prev_vel_world = true_vel.copy()
        acc_body_true = sim.quat_to_rotmat(true_quat).T @ acc_world

        if sim.has_launched and true_pos[0] > 24.0 and sim.data.time > sim.HOLD_SECONDS + 1.5:
            sim.peak_landing_g = max(sim.peak_landing_g, float(np.linalg.norm(acc_body_true) / sim.G0))

        sim.gyro_bias += sim.rng.normal(0.0, 1e-4, size=3) * np.sqrt(dt)
        gyro_meas = true_omega + sim.gyro_bias + sim.rng.normal(0.0, 0.015, size=3)
        accel_meas = acc_body_true + sim.rng.normal(0.0, 0.25, size=3)

        sim.ekf.predict(accel_meas, gyro_meas, dt)
        if sim.step_count % 5 == 0:
            sim.ekf.update_lidar_z(true_pos[2] + sim.rng.normal(0.0, 0.008))
        if sim.step_count % 10 == 0:
            p_gps = true_pos + sim.rng.normal(0.0, [0.03, 0.03, 0.02])
            v_gps = true_vel + sim.rng.normal(0.0, 0.08, size=3)
            yaw_mag = sim.wrap_angle(true_euler[2] + sim.rng.normal(0.0, 0.02))
            sim.ekf.update_gps_odom(p_gps, v_gps, yaw_mag)

        sim.state_buffer.append((sim.ekf.x[0:3].copy(), sim.ekf.x[6:9].copy(), sim.ekf.x[3:6].copy(), gyro_meas.copy()))
        pos_est, euler_est, vel_est, omega_meas_del = sim.state_buffer[0]

        alpha_g = dt / (0.010 + dt)
        sim.omega_filt = (1.0 - alpha_g) * sim.omega_filt + alpha_g * omega_meas_del
        yaw_est = euler_est[2]
        vx_est = np.cos(yaw_est) * vel_est[0] + np.sin(yaw_est) * vel_est[1]
        speed_est = np.hypot(vel_est[0], vel_est[1])

        if sim.airborne and true_pos[2] > sim.apex_z:
            sim.apex_z = float(true_pos[2])

        if not sim.airborne and not sim.has_launched and pos_est[0] > 15.10 and pos_est[2] > 0.40:
            sim.airborne = True
            sim.has_launched = True
            sim.peak_landing_g = 0.0
            sim.apex_z = float(true_pos[2])
        elif sim.airborne and ((pos_est[2] < 0.235 and abs(vel_est[2]) < 2.2) or (sim.data.time > 8.8 and true_pos[2] < 0.21)):
            sim.airborne = False
            if not sim.flight_logged:
                sim.flight_logged = True
                td_x = float(true_pos[0])
                td_g = sim.peak_landing_g
                r_pct = 100.0 * sim.m_rear / sim.TANK_INIT
                f_pct = 100.0 * sim.m_front / sim.TANK_INIT
                ekf_err_cm = 100.0 * float(np.linalg.norm(sim.ekf.x[0:3] - true_pos))

        wrench_des = np.zeros(6)
        wheel_torque, delta_f, delta_r = 0.0, 0.0, 0.0
        if sim.data.time < sim.HOLD_SECONDS:
            _, fx_hold = sim.ground_mpc_step(pos_est[1], yaw_est, vx_est, 0.0, total_mass)
            wheel_torque = np.clip(fx_hold * 0.055, -20.0, 20.0)
        elif not sim.airborne:
            if not sim.has_launched:
                delta_f, fx_cmd = sim.ground_mpc_step(pos_est[1], yaw_est, vx_est, 14.5, total_mass)
                if pos_est[0] > 11.4:
                    delta_f *= max(0.0, 1.0 - (pos_est[0] - 11.4) / 0.8)
                else:
                    ratio_4ws = np.clip((speed_est - 5.0) / 6.0, -0.25, 0.25)
                    delta_r = np.clip(ratio_4ws * delta_f, -0.18, 0.18)
                fx_wheels = np.clip(fx_cmd, -300.0, 560.0)
                wheel_torque = np.clip(fx_wheels * 0.125, -35.0, 68.0)
            else:
                delta_f, fx_brake = sim.ground_mpc_step(pos_est[1], yaw_est, vx_est, 0.0, total_mass)
                delta_f = np.clip(delta_f, -0.18, 0.18)
                wheel_torque = np.clip(fx_brake * 0.08, -38.0, 0.0) if vx_est > 0.25 else 0.0
        else:
            wrench_des, _, _ = sim.aerial_mpc_step(pos_est[2], vel_est[2], euler_est, sim.omega_filt, total_mass)

        u_cmd = sim.allocate_thrusters(wrench_des, sim.m_rear, sim.m_front, sim.u_thrusters)
        alpha = dt / (0.024 + dt)
        sim.u_thrusters = (1.0 - alpha) * sim.u_thrusters + alpha * u_cmd

        mdot_vec = sim.MDOT_MAX * sim.u_thrusters
        sim.m_rear = max(0.0, sim.m_rear - float(np.sum(mdot_vec * sim.REAR_TANK_MASK)) * dt)
        sim.m_front = max(0.0, sim.m_front - float(np.sum(mdot_vec * sim.FRONT_TANK_MASK)) * dt)

        sim.data.ctrl[0:4] = [delta_f, delta_f, delta_r, delta_r]
        sim.data.ctrl[4:8] = [wheel_torque * 0.8, wheel_torque * 0.8, wheel_torque, wheel_torque]
        sim.data.ctrl[8:16] = sim.u_thrusters
        mujoco.mj_step(sim.model, sim.data)

    if not sim.flight_logged:
        td_x = float(sim.data.qpos[0])
        td_g = sim.peak_landing_g
        r_pct = 100.0 * sim.m_rear / sim.TANK_INIT
        f_pct = 100.0 * sim.m_front / sim.TANK_INIT
        ekf_err_cm = 100.0 * float(np.linalg.norm(sim.ekf.x[0:3] - sim.data.qpos[:3]))

    return {
        "trial": trial_idx,
        "seed": seed,
        "apex_z": sim.apex_z,
        "td_x": td_x,
        "peak_g": td_g,
        "r_pct": r_pct,
        "f_pct": f_pct,
        "ekf_err_cm": ekf_err_cm,
    }

if __name__ == "__main__":
    t0 = time.perf_counter()
    print(f"Launching {N_TRIALS} stochastic LCVx+EKF trials across {MAX_WORKERS} CPU workers...")

    completed = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(run_single_trial, i) for i in range(N_TRIALS)]
        for fut in as_completed(futures):
            completed.append(fut.result())

    # Sort deterministically by trial index and write to flight_log.csv in the main process (race-free)
    completed.sort(key=lambda r: r["trial"])
    for r in completed:
        f_num = sim.record_flight(
            f"LCVX_EKF_MC_S{r['seed']}", r["apex_z"], r["td_x"], r["peak_g"], r["r_pct"], r["f_pct"]
        )
        print(
            f"[FLIGHT #{f_num:02d}] Seed={r['seed']} | PeakLoad={r['peak_g']:.2f}g | "
            f"Apex={r['apex_z']:.2f}m | TD_X={r['td_x']:.2f}m | EKF_Err={r['ekf_err_cm']:.1f}cm | N2={r['r_pct']:.0f}%/{r['f_pct']:.0f}%"
        )

    elapsed = time.perf_counter() - t0
    g_vals = [r["peak_g"] for r in completed]
    passes = sum(1 for g in g_vals if g < 3.5)
    print(f"\n=== MULTI-CORE MONTE CARLO SUMMARY ({N_TRIALS} FLIGHTS in {elapsed:.2f}s | {N_TRIALS/elapsed:.1f} flights/s) ===")
    print(f"Pass Rate (< 3.5g): {passes}/{N_TRIALS} ({100*passes/N_TRIALS:.0f}%)")
    print(f"Peak Landing Load  : mean = {np.mean(g_vals):.2f} g | min = {np.min(g_vals):.2f} g | max = {np.max(g_vals):.2f} g")
    print(f"Total Logged Flights in {sim.FLIGHT_LOG_PATH}: {sim.get_total_flights()}")
