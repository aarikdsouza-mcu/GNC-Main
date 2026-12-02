import argparse
import time
import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

from gnc.mpc_controller import RecedingHorizonMPC
from sim.env import MiniMechazillaEnv


def get_rpy_deg(R_IB: np.ndarray) -> tuple[float, float, float]:
    """Returns Roll (x), Pitch (y), Yaw (z) in degrees from body-to-inertial matrix."""
    euler = Rotation.from_matrix(R_IB).as_euler("xyz", degrees=True)
    return float(euler[0]), float(euler[1]), float(euler[2])


def print_telemetry(state: dict, cmd: tuple, rem_prop: float) -> None:
    roll, pitch, yaw = get_rpy_deg(state["R_IB"])
    p_rate, q_rate, r_rate = np.rad2deg(state["omega_B"])
    dx_deg = np.rad2deg(cmd[1])
    dy_deg = np.rad2deg(cmd[2])
    pos = state["pos"]
    vel = state["vel"]

    print(
        f"[t={state['time']:5.2f}s] "
        f"Pos=({pos[0]:5.1f}, {pos[1]:4.1f}, {pos[2]:5.1f})m | "
        f"Vel=({vel[0]:4.1f}, {vel[2]:5.1f})m/s | "
        f"RPY=({roll:+5.2f}, {pitch:+5.2f}, {yaw:+5.2f})deg | "
        f"Rates=({p_rate:+5.1f}, {q_rate:+5.1f}, {r_rate:+5.1f})d/s | "
        f"T={cmd[0]:5.1f}N TVC=({dx_deg:+4.1f},{dy_deg:+4.1f})deg | "
        f"Prop={rem_prop:5.2f}kg",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Run 6-DoF DPP-MPC Booster Launch & Ascent.")
    parser.add_argument("--viewer", action="store_true", help="Render live 3D launch in MuJoCo viewer.")
    args = parser.parse_args()

    env = MiniMechazillaEnv()
    mpc = RecedingHorizonMPC(env.booster)

    pad_pos = np.array([0.0, 0.0, 0.88])
    state = env.reset(pos=pad_pos, vel=np.zeros(3), euler_deg=[0.0, 0.0, 0.0])

    t_meco = 8.4
    mpc_stride = 40
    a_cmd_I = np.array([0.0, 0.0, 18.0])
    clear_logged = False
    meco_logged = False
    last_print_half_sec = -1
    step_idx = 0

    viewer = mujoco.viewer.launch_passive(env.model, env.data) if args.viewer else None
    if viewer is not None:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.booster_id
            viewer.cam.distance = 4.2
            viewer.cam.elevation = -8.0
            viewer.cam.azimuth = 135.0
        for _ in range(25):
            viewer.sync()
            time.sleep(0.016)

    print("=== DPP-MPC LAUNCH & ASCENT TELEMETRY ===", flush=True)

    try:
        while state["time"] < 25.0:
            t_start = time.time()
            t = state["time"]

            if step_idx % mpc_stride == 0:
                a_cmd_I = mpc.solve_ascent_accel(state, p0=pad_pos, t_meco=t_meco)

            cmd = mpc.track_ascent_attitude(state, a_cmd_I, t_meco=t_meco)

            if not clear_logged and state["pos"][2] >= 6.0:
                clear_logged = True
                print(f">>> TOWER CLEARANCE at z = {state['pos'][2]:.2f} m (MPC pitch-over unlocked)", flush=True)

            if not meco_logged and t >= t_meco:
                meco_logged = True
                print(f">>> MECO at t = {t:.2f} s | Transitioning to zero-AoA grid-fin coast", flush=True)

            half_sec_tick = int(t * 2.0)
            if half_sec_tick > last_print_half_sec:
                last_print_half_sec = half_sec_tick
                rem_prop = state["mass_kg"] - env.booster.m_dry
                print_telemetry(state, cmd, rem_prop)

            state = env.step(
                thrust_n=cmd[0],
                delta_x_rad=cmd[1],
                delta_y_rad=cmd[2],
                fin_x_rad=cmd[3],
                fin_y_rad=cmd[4],
                tau_rcs_nm=cmd[5],
                close_arms=False,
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

            if meco_logged and state["vel"][2] <= 0.0:
                rem_prop = state["mass_kg"] - env.booster.m_dry
                roll, pitch, yaw = get_rpy_deg(state["R_IB"])
                print("=== APOGEE REACHED ===", flush=True)
                print(
                    f"Altitude = {state['pos'][2]:.2f} m | Downrange x = {state['pos'][0]:.2f} m | "
                    f"Final RPY = ({roll:+.2f}, {pitch:+.2f}, {yaw:+.2f}) deg | Remaining Propellant = {rem_prop:.2f} kg",
                    flush=True,
                )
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
