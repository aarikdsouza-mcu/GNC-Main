import argparse
import time
import mujoco
import mujoco.viewer
import numpy as np

from gnc.lcvx_guidance import GFoldSolver
from gnc.mpc_controller import RecedingHorizonMPC
from sim.env import MiniMechazillaEnv


def main():
    parser = argparse.ArgumentParser(description="Run 6-DoF Aero-Glide + GFOLD/LCVx + MPC Mission.")
    parser.add_argument("--viewer", action="store_true", help="Render live 3D flight in MuJoCo viewer.")
    args = parser.parse_args()

    env = MiniMechazillaEnv()
    gfold = GFoldSolver(env.booster)
    mpc = RecedingHorizonMPC(env.booster)
    state = env.reset()

    relight_alt = env.mission_cfg["flight_phases"]["relight_altitude_m"]
    collar_target = np.asarray(env.mission_cfg["flight_phases"]["catch_collar_target_m"], dtype=float)
    # Booster center target accounts for +0.69 m collar offset along z_B
    body_target = collar_target - np.array([0.0, 0.0, env.booster.collar_local_z])
    vel_target = np.asarray(env.mission_cfg["flight_phases"]["terminal_velocity_mps"], dtype=float)

    mpc_stride = max(1, int(round(1.0 / (env.mpc_cfg["control_rate_hz"] * env.model.opt.timestep)))) if hasattr(env, "mpc_cfg") else 20

    powered_phase = False
    gfold_traj = None
    relight_time = 0.0
    step_idx = 0
    last_cmd = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    capture_logged = False

    viewer = mujoco.viewer.launch_passive(env.model, env.data) if args.viewer else None

    try:
        while state["time"] < 22.0:
            t_start = time.time()

            # Trigger Phase 1B relight & solve GFOLD/LCVx SOCP at 267 m
            if not powered_phase and state["pos"][2] <= relight_alt:
                powered_phase = True
                relight_time = state["time"]
                print(f"[t = {relight_time:5.2f} s] Relight at z = {state['pos'][2]:.1f} m, x = {state['pos'][0]:.2f} m, vz = {state['vel'][2]:.1f} m/s")
                gfold_traj = gfold.solve_optimal_tf(
                    r0=state["pos"],
                    v0=state["vel"],
                    m0=state["mass_kg"],
                    rf=body_target,
                    vf=vel_target,
                )
                print(f"             GFOLD Optimal tf = {gfold_traj.tf:.2f} s | Predicted Propellant Burn = {gfold_traj.fuel_used_kg:.2f} kg")

            # Run 50 Hz MPC outer loop (reuse commands at 1,000 Hz physics step)
            if step_idx % mpc_stride == 0:
                if not powered_phase:
                    last_cmd = mpc.compute_glide_control(state)
                else:
                    last_cmd = mpc.compute_powered_control(state, gfold_traj, state["time"] - relight_time)

            # Check pneumatic catch-arm trigger (< 0.25 s closure when collar enters catch window)
            collar_pos = state["collar_pos"]
            lat_err = float(np.linalg.norm(collar_pos[:2] - collar_target[:2]))
            vert_err = abs(collar_pos[2] - collar_target[2])
            close_arms = powered_phase and (vert_err < 0.08) and (lat_err < 0.14)

            if close_arms and not capture_logged:
                capture_logged = True
                print(f"[t = {state['time']:5.2f} s] CATCH TRIGGERED | Lateral Error = {lat_err * 100:.2f} cm (target < 1.50 cm) | Remaining Mass = {state['mass_kg']:.2f} kg")

            T_cmd = 0.0 if env.arms_closed else last_cmd[0]
            state = env.step(
                thrust_n=T_cmd,
                delta_x_rad=last_cmd[1],
                delta_y_rad=last_cmd[2],
                fin_x_rad=last_cmd[3],
                fin_y_rad=last_cmd[4],
                tau_rcs_nm=last_cmd[5],
                close_arms=close_arms,
            )
            step_idx += 1

            if viewer is not None:
                if not viewer.is_running():
                    break
                if step_idx % 16 == 0:
                    viewer.cam.lookat[:] = state["pos"]
                    viewer.sync()
                elapsed = time.time() - t_start
                if elapsed < env.model.opt.timestep:
                    time.sleep(env.model.opt.timestep - elapsed)

            if env.arms_closed and state["time"] > relight_time + gfold_traj.tf + 0.6:
                break
            if state["pos"][2] < 1.0:
                print(f"[t = {state['time']:5.2f} s] Ground impact before catch (x = {state['pos'][0]:.2f} m).")
                break
    finally:
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
