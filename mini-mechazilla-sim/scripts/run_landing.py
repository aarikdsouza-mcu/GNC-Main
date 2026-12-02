import argparse
import time
import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

from gnc.eskf_navigation import ErrorStateKalmanFilter, SevenSensorSuiteSim
from gnc.mpc_controller import RecedingHorizonMPC
from sim.env import MiniMechazillaEnv


def get_rpy_deg(R_IB: np.ndarray) -> tuple[float, float, float]:
    euler = Rotation.from_matrix(R_IB).as_euler("xyz", degrees=True)
    return float(euler[0]), float(euler[1]), float(euler[2])


def print_telemetry(phase: str, state: dict, nav_state: dict, cmd: tuple, rem_prop: float) -> None:
    roll, pitch, yaw = get_rpy_deg(state["R_IB"])
    p_rate, q_rate, r_rate = np.rad2deg(state["omega_B"])
    dx_deg = np.rad2deg(cmd[1])
    dy_deg = np.rad2deg(cmd[2])
    cpos = state["collar_pos"]
    vel = state["vel"]
    nav_err_cm = 100.0 * float(np.linalg.norm(nav_state["collar_pos"] - cpos))

    print(
        f"[{phase:5s} t={state['time']:5.2f}s] "
        f"Collar=({cpos[0]:+5.2f},{cpos[1]:+5.2f},{cpos[2]:5.2f})m | "
        f"Vel=({vel[0]:+4.1f},{vel[1]:+4.1f},{vel[2]:+4.1f})m/s | "
        f"RPY=({roll:+5.1f},{pitch:+5.1f},{yaw:+5.1f})d | "
        f"Rates=({p_rate:+4.0f},{q_rate:+4.0f},{r_rate:+4.0f})d/s | "
        f"T={cmd[0]:5.1f}N TVC=({dx_deg:+4.1f},{dy_deg:+4.1f})d | "
        f"NavErr={nav_err_cm:4.1f}cm | Prop={rem_prop:5.2f}kg",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Run 6-DoF Vertical Apogee-to-Tower-Catch Simulation with 7-Sensor ESKF.")
    parser.add_argument("--viewer", action="store_true", help="Render live 3D descent & catch in MuJoCo viewer.")
    parser.add_argument("--cam", type=str, default="track", help="Initial camera name.")
    args = parser.parse_args()

    env = MiniMechazillaEnv()
    mpc = RecedingHorizonMPC(env.booster)

    apogee_pos = np.array([35.0, 4.5, 500.0])
    apogee_vel = np.array([0.0, 0.0, 0.0])
    state = env.reset(pos=apogee_pos, vel=apogee_vel, euler_deg=[0.5, 3.0, 0.0])
    env.mass_kg = 50.0
    env._sync_mass_properties()
    mujoco.mj_forward(env.model, env.data)
    state = env.get_state()

    dt = float(env.model.opt.timestep)
    sensors = SevenSensorSuiteSim(seed=42)
    eskf = ErrorStateKalmanFilter(
        pos0=state["pos"] + np.array([0.03, -0.02, 0.05]),
        vel0=state["vel"].copy(),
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
    last_print_half_sec = -1
    step_idx = 0

    viewer = mujoco.viewer.launch_passive(env.model, env.data) if args.viewer else None
    if viewer is not None:
        cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, args.cam)
        with viewer.lock():
            if cam_id >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = cam_id
            else:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = env.booster_id
                viewer.cam.distance = 4.6
                viewer.cam.elevation = -12.0
                viewer.cam.azimuth = 135.0
        for _ in range(25):
            viewer.sync()
            time.sleep(0.016)

    print("=== VERTICAL APOGEE-TO-MECHAZILLA CATCH TELEMETRY (7-SENSOR ESKF CLOSED-LOOP) ===", flush=True)

    try:
        while state["time"] < 45.0:
            t_start = time.time()
            t = state["time"]
            pos_true = state["pos"]
            vel_true = state["vel"]
            R_true = state["R_IB"]
            yaw_true = float(np.arctan2(R_true[1, 0], R_true[0, 0]))

            # 1 & 2. Dual-IMU propagation (1,000 Hz effective via step prediction)
            a_I_true = (vel_true - prev_vel_true) / dt if step_idx > 0 else np.zeros(3)
            prev_vel_true = vel_true.copy()
            f_B_true = R_true.T @ (a_I_true - eskf.g_I)
            ign_transient = ignition_t is not None and (t - ignition_t) < 0.15
            imu_meas = sensors.sample_dual_imu(f_B_true, state["omega_B"], dt, ign_transient)
            eskf.predict(imu_meas, dt)

            # 3. Barometer (100 Hz)
            if (t - last_baro_t) >= 0.01 - 1e-6:
                last_baro_t = t
                eskf.update_baro(sensors.sample_baro(pos_true[2]))

            # 4. RTK-GNSS + Magnetometer (20 Hz)
            if (t - last_gnss_t) >= 0.05 - 1e-6:
                last_gnss_t = t
                gnss_meas = sensors.sample_gnss_mag(pos_true, vel_true, yaw_true)
                if gnss_meas is not None:
                    eskf.update_gnss_mag(gnss_meas)

            # 5. Downward LiDAR / mmWave Radar (100 Hz, < 145 m)
            if (t - last_lidar_t) >= 0.01 - 1e-6:
                last_lidar_t = t
                lidar_meas = sensors.sample_lidar(pos_true, vel_true, R_true)
                if lidar_meas is not None:
                    eskf.update_lidar(lidar_meas)

            # 6. Optical Flow (100 Hz, < 52 m)
            if (t - last_flow_t) >= 0.01 - 1e-6:
                last_flow_t = t
                flow_meas = sensors.sample_optical_flow(pos_true, vel_true)
                if flow_meas is not None:
                    eskf.update_optical_flow(flow_meas)

            # 7. Tower Stereo / AprilTag Fiducial Vision (50 Hz, < 18.5 m)
            if (t - last_vision_t) >= 0.02 - 1e-6:
                last_vision_t = t
                vis_meas = sensors.sample_tower_vision(pos_true, yaw_true)
                if vis_meas is not None:
                    eskf.update_tower_vision(vis_meas)

            # Guidance & Control runs on ESKF-estimated state
            nav_state = eskf.get_nav_state(state)
            cpos_nav = nav_state["collar_pos"]
            vel_nav = nav_state["vel"]
            cpos_true = state["collar_pos"]

            if not powered and cpos_nav[2] <= ignition_collar_z:
                powered = True
                ignition_t = t
                print(
                    f">>> LANDING BURN IGNITION at t = {t:.2f} s | Est Collar z = {cpos_nav[2]:.1f} m, "
                    f"x = {cpos_nav[0]:+.2f} m, y = {cpos_nav[1]:+.2f} m, vz = {vel_nav[2]:.1f} m/s",
                    flush=True,
                )

            if (
                not arms_triggered
                and abs(cpos_nav[0]) < 0.14
                and abs(cpos_nav[1]) < 0.14
                and 4.16 <= cpos_nav[2] <= 4.35
                and abs(vel_nav[0]) < 0.6
                and abs(vel_nav[1]) < 0.6
            ):
                arms_triggered = True
                print(
                    f">>> CHOPSTICKS CLOSING at t = {t:.2f} s | Est Collar=({cpos_nav[0]:+.3f}, {cpos_nav[1]:+.3f}, {cpos_nav[2]:.3f}) m",
                    flush=True,
                )

            if (
                arms_triggered
                and not hovering
                and not hover_done
                and 4.16 <= cpos_nav[2] <= 4.23
                and abs(vel_nav[2]) < 0.45
            ):
                hovering = True
                hover_start_t = t
                print(
                    f">>> HOVERING BETWEEN ARMS at t = {t:.2f} s | Est Collar=({cpos_nav[0]:+.3f}, {cpos_nav[1]:+.3f}, {cpos_nav[2]:.3f}) m",
                    flush=True,
                )

            if hovering and hover_start_t is not None and (t - hover_start_t) >= hover_duration_s:
                hovering = False
                hover_done = True
                hover_done_t = t
                p_target = p_seat.copy()
                print(
                    f">>> HOVER COMPLETE ({hover_duration_s:.1f}s) - LOWERING TO PADS at t = {t:.2f} s",
                    flush=True,
                )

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
                rem_prop = state["mass_kg"] - env.booster.m_dry
                err_cm = 100.0 * float(np.linalg.norm(cpos_nav - cpos_true))
                print(
                    f">>> TOWER CATCH & MECO at t = {t:.2f} s | True Collar=({cpos_true[0]:+.3f}, {cpos_true[1]:+.3f}, {cpos_true[2]:.3f}) m | "
                    f"ESKF Err = {err_cm:.2f} cm | Remaining Propellant = {rem_prop:.2f} kg",
                    flush=True,
                )

            cmd = mpc.solve_landing_accel(
                nav_state,
                p_target=p_target,
                powered=(powered and not captured),
                hover=hovering,
            )

            if captured:
                phase = "CATCH"
            elif hovering:
                phase = "HOVER"
            elif powered:
                phase = "BURN "
            else:
                phase = "GLIDE"

            half_sec_tick = int(t * 2.0)
            if half_sec_tick > last_print_half_sec:
                last_print_half_sec = half_sec_tick
                rem_prop = state["mass_kg"] - env.booster.m_dry
                print_telemetry(phase, state, nav_state, cmd, rem_prop)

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

            if viewer is not None:
                if not viewer.is_running():
                    break
                if step_idx % 16 == 0:
                    viewer.sync()
                elapsed = time.time() - t_start
                if elapsed < env.model.opt.timestep:
                    time.sleep(env.model.opt.timestep - elapsed)

            if captured and capture_time is not None and (t - capture_time) >= 2.0:
                roll, pitch, yaw = get_rpy_deg(state["R_IB"])
                final_err_cm = 100.0 * float(np.linalg.norm(nav_state["collar_pos"] - state["collar_pos"]))
                print("=== TOWER CAPTURE VERIFIED (CLOSED-LOOP ESKF) ===", flush=True)
                print(
                    f"Suspended Collar Pos = ({state['collar_pos'][0]:+.3f}, {state['collar_pos'][1]:+.3f}, {state['collar_pos'][2]:.3f}) m | "
                    f"Settled RPY = ({roll:+.2f}, {pitch:+.2f}, {yaw:+.2f}) deg | Final ESKF Error = {final_err_cm:.2f} cm",
                    flush=True,
                )
                break

            if cpos_true[2] < 1.5:
                print(f"!!! GROUND IMPACT at t = {t:.2f} s", flush=True)
                break

        if viewer is not None:
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.016)
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
