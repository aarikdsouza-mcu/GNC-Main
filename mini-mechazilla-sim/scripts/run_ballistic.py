import argparse
import time
import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

from sim.env import MiniMechazillaEnv


def get_rpy_deg(R_IB: np.ndarray) -> tuple[float, float, float]:
    euler = Rotation.from_matrix(R_IB).as_euler("xyz", degrees=True)
    return float(euler[0]), float(euler[1]), float(euler[2])


def print_telemetry(state: dict) -> None:
    roll, pitch, yaw = get_rpy_deg(state["R_IB"])
    p_rate, q_rate, r_rate = np.rad2deg(state["omega_B"])
    pos = state["pos"]
    vel = state["vel"]

    print(
        f"[BALLISTIC t={state['time']:5.2f}s] "
        f"Pos=({pos[0]:+6.2f},{pos[1]:+6.2f},{pos[2]:5.1f})m | "
        f"Vel=({vel[0]:+5.1f},{vel[1]:+5.1f},{vel[2]:+5.1f})m/s | "
        f"RPY=({roll:+6.1f},{pitch:+6.1f},{yaw:+6.1f})d | "
        f"Rates=({p_rate:+4.0f},{q_rate:+4.0f},{r_rate:+4.0f})d/s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Run Uncontrolled 6-DoF Ballistic & Aerodynamic Drop.")
    parser.add_argument("--viewer", action="store_true", help="Render live 3D ballistic drop in MuJoCo viewer.")
    args = parser.parse_args()

    env = MiniMechazillaEnv()

    # Exact same 500 m apogee initial condition as controlled landing, with zero control inputs
    apogee_pos = np.array([35.0, 4.5, 500.0])
    apogee_vel = np.array([0.0, 0.0, 0.0])
    state = env.reset(pos=apogee_pos, vel=apogee_vel, euler_deg=[0.5, 3.0, 0.0])
    env.mass_kg = 50.0
    env._sync_mass_properties()
    mujoco.mj_forward(env.model, env.data)
    state = env.get_state()

    impacted = False
    impact_time = None
    last_print_half_sec = -1
    step_idx = 0

    viewer = mujoco.viewer.launch_passive(env.model, env.data) if args.viewer else None
    if viewer is not None:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.booster_id
            viewer.cam.distance = 6.5
            viewer.cam.elevation = -14.0
            viewer.cam.azimuth = 135.0
        for _ in range(25):
            viewer.sync()
            time.sleep(0.016)

    print("=== UNCONTROLLED BALLISTIC & AERODYNAMIC DROP TELEMETRY ===", flush=True)

    try:
        while state["time"] < 40.0:
            t_start = time.time()
            t = state["time"]

            half_sec_tick = int(t * 2.0)
            if half_sec_tick > last_print_half_sec:
                last_print_half_sec = half_sec_tick
                print_telemetry(state)

            # Pure unguided free-fall + passive aerodynamics (all actuators = 0)
            state = env.step(
                thrust_n=0.0,
                delta_x_rad=0.0,
                delta_y_rad=0.0,
                fin_x_rad=0.0,
                fin_y_rad=0.0,
                tau_rcs_nm=0.0,
                close_arms=False,
            )
            step_idx += 1

            nozzle_z = state["thrust_pos"][2]
            collar_z = state["collar_pos"][2]
            if not impacted and (nozzle_z <= 0.03 or collar_z <= 0.24):
                impacted = True
                impact_time = t
                pos = state["pos"]
                vel = state["vel"]
                drift_from_apogee = pos[:2] - apogee_pos[:2]
                dist_from_tower = float(np.linalg.norm(pos[:2]))
                print(
                    f"\n>>> BALLISTIC GROUND IMPACT at t = {t:.2f} s\n"
                    f"    Impact Coords (x, y)   = ({pos[0]:+.2f} m, {pos[1]:+.2f} m)\n"
                    f"    Aero Drift from Apogee = ({drift_from_apogee[0]:+.2f} m, {drift_from_apogee[1]:+.2f} m)\n"
                    f"    Miss Distance vs Tower = {dist_from_tower:.2f} m\n"
                    f"    Impact Velocity        = ({vel[0]:+.2f}, {vel[1]:+.2f}, {vel[2]:+.2f}) m/s "
                    f"(Speed = {np.linalg.norm(vel):.2f} m/s)\n",
                    flush=True,
                )

            if viewer is not None:
                if not viewer.is_running():
                    break
                if step_idx % 16 == 0:
                    viewer.sync()
                elapsed = time.time() - t_start
                if elapsed < env.model.opt.timestep:
                    time.sleep(env.model.opt.timestep - elapsed)

            if impacted and impact_time is not None and (t - impact_time) >= 1.5:
                print("=== BALLISTIC SIMULATION COMPLETE ===", flush=True)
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
