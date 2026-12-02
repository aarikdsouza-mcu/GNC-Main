import time
import numpy as np
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("models/cybertruck_1_4.xml")
data = mujoco.MjData(model)

# Generate a closed figure-eight reference track (Lissajous curve)
# Length ~24 m, width ~10 m — sized for 1:4 scale agility
t_wp = np.linspace(0, 2 * np.pi, 400, endpoint=False)
TRACK_X = 12.0 * np.sin(t_wp)
TRACK_Y = 5.0 * np.sin(2.0 * t_wp)
WAYPOINTS = np.column_stack([TRACK_X, TRACK_Y])

def wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

def get_lookahead_target(pos_xy: np.ndarray, lookahead_dist: float) -> np.ndarray:
    dists = np.linalg.norm(WAYPOINTS - pos_xy, axis=1)
    closest_idx = int(np.argmin(dists))
    n = len(WAYPOINTS)
    for offset in range(1, n):
        idx = (closest_idx + offset) % n
        if np.linalg.norm(WAYPOINTS[idx] - pos_xy) >= lookahead_dist:
            return WAYPOINTS[idx]
    return WAYPOINTS[(closest_idx + 10) % n]

WHEELBASE = 0.9088  # 1:4 scale wheelbase (m)
last_print = 0.0

with mujoco.viewer.launch_passive(model, data) as viewer:
    viewer.cam.distance = 6.5
    viewer.cam.elevation = -25
    viewer.cam.azimuth = 135

    while viewer.is_running():
        step_start = time.time()
        t = data.time

        # 1. Ground-truth chassis state
        pos = data.qpos[:3].copy()
        quat = data.qpos[3:7].copy()
        vel_world = data.qvel[:3].copy()
        yaw_rate = data.qvel[5]

        w, x, y, z = quat
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        # Body-frame forward and lateral speed
        cos_y, sin_y = np.cos(yaw), np.sin(yaw)
        vx_body = cos_y * vel_world[0] + sin_y * vel_world[1]
        vy_body = -sin_y * vel_world[0] + cos_y * vel_world[1]
        speed = np.hypot(vx_body, vy_body)

        # 2. Pure-Pursuit Lateral Guidance
        lookahead = np.clip(1.4 + 0.25 * speed, 1.4, 3.2)
        target = get_lookahead_target(pos[:2], lookahead)
        dx, dy = target[0] - pos[0], target[1] - pos[1]
        alpha = wrap_angle(np.arctan2(dy, dx) - yaw)

        # Curvature kappa = 2 * sin(alpha) / L_d
        curvature = 2.0 * np.sin(alpha) / lookahead
        delta_front = np.clip(np.arctan(WHEELBASE * curvature), -0.55, 0.55)

        # Speed-adaptive 4WS:
        # Counter-phase (-0.30) below 5 m/s for tight turns -> in-phase (+0.25) above 9 m/s
        ratio_4ws = np.clip((speed - 5.0) / 6.0, -0.30, 0.25)
        delta_rear = np.clip(ratio_4ws * delta_front, -0.20, 0.20)

        # 3. Curvature-Aware Longitudinal Speed Control
        # Slow down automatically for tight hairpins, accelerate on straights
        target_speed = np.clip(11.5 - 6.5 * abs(curvature), 4.5, 11.0)
        speed_err = target_speed - vx_body
        base_torque = np.clip(12.0 * speed_err, -35.0, 42.0)

        # Simple Torque Vectoring: differential rear torque assists yaw rate
        desired_yaw_rate = vx_body * curvature
        yaw_rate_err = desired_yaw_rate - yaw_rate
        tv_diff = np.clip(18.0 * yaw_rate_err, -15.0, 15.0)

        u_fl = np.clip(base_torque * 0.42, -40.0, 40.0)
        u_fr = np.clip(base_torque * 0.42, -40.0, 40.0)
        u_rl = np.clip(base_torque * 0.58 - tv_diff, -55.0, 55.0)
        u_rr = np.clip(base_torque * 0.58 + tv_diff, -55.0, 55.0)

        # Apply ground controls; keep all 10 thrusters strictly OFF
        data.ctrl[0:4] = [delta_front, delta_front, delta_rear, delta_rear]
        data.ctrl[4:8] = [u_fl, u_fr, u_rl, u_rr]
        data.ctrl[8:18] = 0.0

        # Print telemetry every 1.0 second
        if t - last_print >= 1.0:
            lateral_g = (vx_body * yaw_rate) / 9.81
            print(
                f"t={t:5.1f}s | speed={vx_body:4.1f} m/s | "
                f"steer_f={np.rad2deg(delta_front):5.1f}° | steer_r={np.rad2deg(delta_rear):5.1f}° | "
                f"lat_G={lateral_g:+.2f}G"
            )
            last_print = t

        viewer.cam.lookat[:] = pos
        mujoco.mj_step(model, data)
        viewer.sync()

        elapsed = time.time() - step_start
        if elapsed < model.opt.timestep:
            time.sleep(model.opt.timestep - elapsed)
