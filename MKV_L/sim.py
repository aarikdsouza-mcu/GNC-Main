import os
import math
import time
from operator import itemgetter
import numpy as np
import mujoco
import mujoco.viewer
from gnc_core import GuidanceSystem, NavigationEstimator, FlightController


# Modes: "MANUAL" (Arrow keys), "STEP_SNAP", "WEAVE_3_5MS", "BARREL_ROLL", "LAG_SWEEP"
MISSION_MODE         = "MANUAL"
NOMINAL_VALVE_LAG_MS = 10
INFINITE_TEST_GAS    = True

# GLFW Keycodes for MuJoCo key_callback
KEY_RIGHT = 262
KEY_LEFT  = 263
KEY_DOWN  = 264
KEY_UP    = 265
KEY_SPACE = 32
KEY_Q     = 81
KEY_E     = 69


def add_3d_label(scn, pos, text, rgba=(0.2, 1.0, 0.7, 0.95)):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        type=mujoco.mjtGeom.mjGEOM_LABEL,
        size=np.zeros(3),
        pos=np.array(pos, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=np.array(rgba, dtype=np.float32),
    )
    g.label = text[:99]
    scn.ngeom += 1


def run_simulation():
    xml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leap_n2_dacs_10kg.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    data.qpos[0:3] = [0.0, 0.0, 2.00]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    body_id = model.body("leap_body").id
    qpos, qvel, ctrl, mocap_pos = data.qpos, data.qvel, data.ctrl, data.mocap_pos
    geom_rgba = model.geom_rgba

    div_plumes = (
        (model.geom("plume_down_core").id,  model.geom("plume_down_outer").id),
        (model.geom("plume_up_core").id,    model.geom("plume_up_outer").id),
        (model.geom("plume_left_core").id,  model.geom("plume_left_outer").id),
        (model.geom("plume_right_core").id, model.geom("plume_right_outer").id),
    )
    acs_plumes = (
        model.geom("plume_p_up").id, model.geom("plume_p_down").id,
        model.geom("plume_y_left").id, model.geom("plume_y_right").id,
        model.geom("plume_r_cw").id, model.geom("plume_r_ccw").id,
    )

    guidance = GuidanceSystem(MISSION_MODE, NOMINAL_VALVE_LAG_MS)
    nav = NavigationEstimator(80.0, INFINITE_TEST_GAS)
    controller = FlightController(MISSION_MODE, 80.0, 120.0)
    unpack_cmds = itemgetter(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

    peak_burst_g = 0.0
    inst_g = 1.0

    def on_key(keycode):
        nonlocal peak_burst_g
        step = 0.18
        if keycode == KEY_UP:
            guidance.mode = "MANUAL"
            guidance.nudge_manual(dz=step)
            peak_burst_g = 0.0
        elif keycode == KEY_DOWN:
            guidance.mode = "MANUAL"
            guidance.nudge_manual(dz=-step)
            peak_burst_g = 0.0
        elif keycode == KEY_LEFT:
            guidance.mode = "MANUAL"
            guidance.nudge_manual(dy=step)
            peak_burst_g = 0.0
        elif keycode == KEY_RIGHT:
            guidance.mode = "MANUAL"
            guidance.nudge_manual(dy=-step)
            peak_burst_g = 0.0
        elif keycode == KEY_Q:
            guidance.mode = "MANUAL"
            guidance.nudge_manual(droll=-math.radians(30.0))
        elif keycode == KEY_E:
            guidance.mode = "MANUAL"
            guidance.nudge_manual(droll=math.radians(30.0))
        elif keycode == KEY_SPACE:
            guidance.mode = "MANUAL"
            guidance.nudge_manual(reset=True)
            controller.reset_integrators()
            peak_burst_g = 0.0

    dt = model.opt.timestep
    steps_per_frame = 16

    print("\n=== LEAP-N2 ARROW PILOT | Arrows: Move | Q/E: Roll | Space: Reset | [ ]: Cameras ===\n")

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = model.camera("chase_cam").id

        while viewer.is_running():
            frame_start = time.time()

            for _ in range(steps_per_frame):
                t = data.time
                g_out = guidance.update(t, dt)
                if guidance.step_changed:
                    controller.reset_integrators()
                    peak_burst_g = 0.0

                state = (
                    qpos.item(0), qpos.item(1), qpos.item(2),
                    qpos.item(3), qpos.item(4), qpos.item(5), qpos.item(6),
                    qvel.item(0), qvel.item(1), qvel.item(2),
                    qvel.item(3), qvel.item(4), qvel.item(5),
                )

                delayed_cmds = controller.compute_actuators(
                    t, dt, nav.current_mass, state, g_out, nav
                )
                ctrl[:] = delayed_cmds

                if not INFINITE_TEST_GAS:
                    model.body_mass[body_id] = nav.update_mass(delayed_cmds, dt)

                mujoco.mj_step(model, data)

                u_dn, u_up, u_lt, u_rt, u_pu, u_pd, u_yl, u_yr, u_rc, u_rk = unpack_cmds(delayed_cmds)
                fy_act = 150.0 * (u_rt - u_lt)
                fz_act = 150.0 * (u_dn - u_up) - nav.current_mass * 9.81
                inst_g = math.hypot(fy_act, fz_act) / (nav.current_mass * 9.81)
                if inst_g > peak_burst_g:
                    peak_burst_g = inst_g

            x_t, y_t, z_t, vy_t, vz_t, _, _, roll_cmd, _, lag_ms = g_out
            mocap_pos[0:1] = [[x_t, y_t, z_t]]

            for idx, u_val in enumerate((u_dn, u_up, u_lt, u_rt)):
                c_id, o_id = div_plumes[idx]
                if u_val > 0.5:
                    geom_rgba[c_id, 3] = 0.95
                    geom_rgba[o_id, 3] = 0.65
                else:
                    geom_rgba[c_id, 3] *= 0.45
                    geom_rgba[o_id, 3] *= 0.45

            for idx, u_val in enumerate((u_pu, u_pd, u_yl, u_yr, u_rc, u_rk)):
                gid = acs_plumes[idx]
                if u_val > 0.5:
                    geom_rgba[gid, 3] = 0.92
                else:
                    geom_rgba[gid, 3] *= 0.45

            # --- 3D Floating Tactical HUD in viewer.user_scn ---
            px, py, pz = qpos.item(0), qpos.item(1), qpos.item(2)
            pos_err_cm = 100.0 * math.hypot(y_t - py, z_t - pz)
            spd_mps = math.hypot(qvel.item(1), qvel.item(2))
            roll_deg = math.degrees(roll_cmd) % 360.0

            viewer.user_scn.ngeom = 0
            hud_color = (0.2, 1.0, 0.5, 0.95) if pos_err_cm <= 10.0 else (1.0, 0.75, 0.2, 0.95)

            add_3d_label(
                viewer.user_scn,
                (px, py, pz + 0.42),
                f"[{guidance.mode}] {spd_mps:.2f}m/s | {inst_g:.2f}G (Pk {peak_burst_g:.2f}G) | Roll {roll_deg:.0f}d | Err {pos_err_cm:.1f}cm",
                rgba=hud_color,
            )

            active_div = "".join(
                lbl for lbl, u in zip(("D ", "U ", "L ", "R "), (u_dn, u_up, u_lt, u_rt)) if u > 0.5
            ) or "IDLE"
            add_3d_label(
                viewer.user_scn,
                (x_t, y_t, z_t + 0.14),
                f"TGT ({y_t:+.2f}, {z_t:.2f}) | DIV: {active_div}",
                rgba=(1.0, 0.35, 0.30, 0.95),
            )

            viewer.sync()

            print(
                f"\rMode:{guidance.mode:<11} | Spd:{spd_mps:4.2f}m/s | Burst:{peak_burst_g:4.2f}G | "
                f"Roll:{roll_deg:5.1f}d | Err:{pos_err_cm:4.1f}cm | DIV:{active_div:<8}",
                end="",
                flush=True,
            )

            sleep_dt = (dt * steps_per_frame) - (time.time() - frame_start)
            if sleep_dt > 0:
                time.sleep(sleep_dt)


if __name__ == "__main__":
    run_simulation()
