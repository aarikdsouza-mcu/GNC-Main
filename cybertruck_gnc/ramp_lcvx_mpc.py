from collections import deque
import time
import numpy as np
import mujoco
import mujoco.viewer
import csv
import os
from datetime import datetime

FLIGHT_LOG_PATH = "flight_log.csv"
FLIGHT_LOG_FIELDS = [
    "flight_num", "timestamp", "controller", "apex_z_m",
    "touchdown_x_m", "peak_landing_g", "n2_rear_pct", "n2_front_pct", "pass_3_5g"
]

def get_total_flights() -> int:
    if not os.path.exists(FLIGHT_LOG_PATH):
        return 0
    with open(FLIGHT_LOG_PATH, "r", newline="") as f:
        rows = list(csv.DictReader(f))
        return len(rows)

def record_flight(controller_name: str, apex_z: float, td_x: float, peak_g: float, r_pct: float, f_pct: float) -> int:
    flight_num = get_total_flights() + 1
    file_exists = os.path.exists(FLIGHT_LOG_PATH)
    with open(FLIGHT_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FLIGHT_LOG_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            "flight_num": flight_num,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "controller": controller_name,
            "apex_z_m": f"{apex_z:.2f}",
            "touchdown_x_m": f"{td_x:.2f}",
            "peak_landing_g": f"{peak_g:.2f}",
            "n2_rear_pct": f"{r_pct:.1f}",
            "n2_front_pct": f"{f_pct:.1f}",
            "pass_3_5g": "PASS" if peak_g < 3.5 else "FAIL"
        })
    return flight_num

from scipy.optimize import lsq_linear, minimize

model = mujoco.MjModel.from_xml_path("models/cybertruck_1_4.xml")
data = mujoco.MjData(model)

DRY_MASS = 44.43
TANK_INIT = 1.38  # kg N2 per tank
G0 = 9.80665
ISP = 63.73       # s
INERTIA_DIAG = np.array([1.30, 7.20, 7.65])

HOLD_SECONDS = 5.0
LAG_SECONDS = 0.050
DELAY_STEPS = max(1, int(round(LAG_SECONDS / model.opt.timestep)))

THRUSTER_SITES = [
    "t_rear_1", "t_rear_4",
    "t_down_fl", "t_down_fr", "t_down_rl", "t_down_rr",
    "t_front_l", "t_front_r"
]
SITE_IDS = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in THRUSTER_SITES]

# Symmetric Main Rear boost thrusters T1 & T4 (1110.4 N total) + 4 Corner lift + 2 Front pitch
THRUSTER_FORCES = np.array([
    [555.2, 0.0, 0.0], [555.2, 0.0, 0.0],
    [0.0, 0.0, 381.9], [0.0, 0.0, 381.9], [0.0, 0.0, 381.9], [0.0, 0.0, 381.9],
    [-277.6, 0.0, 0.0], [-277.6, 0.0, 0.0]
])
THRUST_MAGS = np.linalg.norm(THRUSTER_FORCES, axis=1)
MDOT_MAX = THRUST_MAGS / (ISP * G0)

REAR_TANK_MASK = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
FRONT_TANK_MASK = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=float)

PLUME_DIRS_BODY = np.array([
    [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, -1.0],
    [1.0, 0.0, 0.0],  [1.0, 0.0, 0.0]
])
PLUME_COLORS = np.array([
    [1.0, 0.45, 0.08, 0.78], [1.0, 0.45, 0.08, 0.78],
    [0.25, 0.90, 1.0, 0.80], [0.25, 0.90, 1.0, 0.80],
    [0.25, 0.90, 1.0, 0.80], [0.25, 0.90, 1.0, 0.80],
    [0.25, 1.0, 0.50, 0.78], [0.25, 1.0, 0.50, 0.78]
], dtype=np.float32)

B = np.zeros((6, 8))
for i, sid in enumerate(SITE_IDS):
    r = model.site_pos[sid]
    f = THRUSTER_FORCES[i]
    B[:3, i] = f
    B[3:, i] = np.cross(r, f)

def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ])

def quat_to_euler(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw])

def allocate_thrusters(wrench_des: np.ndarray, m_rear: float, m_front: float, u_prev: np.ndarray) -> np.ndarray:
    active = THRUST_MAGS > 0.0
    if m_rear <= 1e-4:
        active[REAR_TANK_MASK > 0] = False
    if m_front <= 1e-4:
        active[FRONT_TANK_MASK > 0] = False

    idx = np.where(active)[0]
    if len(idx) == 0:
        return np.zeros(8)

    weights = np.array([1.0, 0.3, 1.4, 5.0, 5.0, 2.0])
    A_w = B[:, idx] * weights[:, None]
    b_w = wrench_des * weights

    n_act = len(idx)
    A_reg = np.vstack([A_w, 12.0 * np.eye(n_act), 22.0 * np.eye(n_act)])
    b_reg = np.concatenate([b_w, np.zeros(n_act), 22.0 * u_prev[idx]])

    res = lsq_linear(A_reg, b_reg, bounds=(0.0, 1.0), method="trf")
    u_out = np.zeros(8)
    u_out[idx] = res.x
    return u_out

def render_thruster_plumes(viewer, u_thrusters: np.ndarray):
    scn = viewer.user_scn
    scn.ngeom = 0
    identity_mat = np.eye(3).flatten()

    for i, throttle in enumerate(u_thrusters):
        if throttle < 0.03 or scn.ngeom + 2 > scn.maxgeom:
            continue

        sid = SITE_IDS[i]
        p_start = data.site_xpos[sid].copy()
        R_world = data.site_xmat[sid].reshape(3, 3)
        dir_world = R_world @ PLUME_DIRS_BODY[i]

        flicker = 0.94 + 0.12 * np.random.rand()
        plume_len = (0.09 + 0.40 * throttle) * flicker
        p_end = p_start + dir_world * plume_len

        g_outer = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g_outer, type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.zeros(3), pos=np.zeros(3), mat=identity_mat, rgba=PLUME_COLORS[i]
        )
        mujoco.mjv_connector(
            g_outer, type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            width=0.014 + 0.015 * throttle, from_=p_start, to=p_end
        )
        scn.ngeom += 1

        g_core = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g_core, type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            size=np.zeros(3), pos=np.zeros(3), mat=identity_mat,
            rgba=np.array([1.0, 0.96, 0.85, 0.92], dtype=np.float32)
        )
        mujoco.mjv_connector(
            g_core, type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            width=0.007 + 0.006 * throttle, from_=p_start, to=p_start + dir_world * (plume_len * 0.55)
        )
        scn.ngeom += 1

WHEELBASE = 0.9088
def ground_mpc_step(y0: float, psi0: float, vx0: float, v_ref: float, mass: float, N: int = 14, dt: float = 0.04):
    v = max(abs(vx0), 1.5)
    y_pred = y0 + v * np.sin(psi0) * LAG_SECONDS

    A_lat = np.array([[1.0, v * dt], [0.0, 1.0]])
    B_lat = np.array([[0.0], [(v / WHEELBASE) * dt]])
    Sx = np.zeros((2 * N, 2))
    Su = np.zeros((2 * N, N))
    Ap = np.eye(2)
    for k in range(N):
        Ap = A_lat @ Ap
        Sx[2*k:2*k+2, :] = Ap
        for j in range(k + 1):
            Su[2*k:2*k+2, j:j+1] = np.linalg.matrix_power(A_lat, k - j) @ B_lat

    Q_lat = np.kron(np.eye(N), np.diag([20.0, 14.0]))
    R_lat = np.eye(N) * 5.5
    U_lat = -np.linalg.solve(Su.T @ Q_lat @ Su + R_lat, Su.T @ Q_lat @ (Sx @ np.array([y_pred, psi0])))
    delta_f = float(np.clip(U_lat[0], -0.32, 0.32))

    Sx_l = np.ones((N, 1))
    Su_l = np.tril(np.ones((N, N))) * (dt / mass)
    Q_lon = np.eye(N) * 18.0
    R_lon = np.eye(N) * 0.0012
    e_v = np.array([vx0 - v_ref])
    U_lon = -np.linalg.solve(Su_l.T @ Q_lon @ Su_l + R_lon, Su_l.T @ Q_lon @ (Sx_l @ e_v))
    fx_cmd = float(U_lon[0])

    return delta_f, fx_cmd

# Lossless Convexification (LCVx) Minimum-Fuel Powered-Descent Solver
_lcvx_prev_fz = None
def solve_lcvx_descent(z0: float, vz0: float, mass: float, N: int = 10) -> tuple[float, float]:
    global _lcvx_prev_fz
    z_ground = 0.175
    vz_touch = -0.35

    h_rem = max(0.02, z0 - z_ground)
    v_down = max(0.35, -vz0)
    a_nom = 16.5  # m/s^2 net upward deceleration (~2.68g total load < 3.5g)
    tf_est = (v_down + np.sqrt(v_down**2 + 2.0 * a_nom * h_rem)) / (a_nom + G0 * 0.4)
    tf = float(np.clip(tf_est, 0.12, 0.75))
    dt = tf / N

    t_min = 0.0
    t_max = 1480.0

    def obj(w):
        fz = w[:N]
        gamma = w[N:]
        return np.sum(gamma) * dt + 1e-6 * np.sum(np.diff(fz)**2)

    Az = np.zeros((N, N))
    Av = np.zeros((N, N))
    bz = np.zeros(N)
    bv = np.zeros(N)
    for k in range(1, N + 1):
        t_k = k * dt
        bz[k - 1] = z0 + vz0 * t_k - 0.5 * G0 * (t_k**2)
        bv[k - 1] = vz0 - G0 * t_k
        for j in range(k):
            Az[k - 1, j] = ((k - j - 0.5) * (dt**2)) / mass
            Av[k - 1, j] = dt / mass

    def eq_con(w):
        fz = w[:N]
        z_N = bz[-1] + Az[-1] @ fz
        vz_N = bv[-1] + Av[-1] @ fz
        return np.array([z_N - z_ground, vz_N - vz_touch])

    def ineq_con(w):
        fz = w[:N]
        gamma = w[N:]
        z_traj = bz + Az @ fz
        return np.concatenate([
            gamma - fz,
            gamma + fz,
            z_traj - z_ground
        ])

    bounds = [(t_min, t_max)] * N + [(t_min, t_max)] * N

    if _lcvx_prev_fz is not None and len(_lcvx_prev_fz) == N:
        fz_init = np.clip(_lcvx_prev_fz, t_min, t_max)
    else:
        fz_init = np.full(N, np.clip(mass * (G0 + a_nom), t_min, t_max))
    w0 = np.concatenate([fz_init, fz_init])

    res = minimize(
        obj, w0, method="SLSQP", bounds=bounds,
        constraints=[
            {"type": "eq", "fun": eq_con},
            {"type": "ineq", "fun": ineq_con}
        ],
        options={"maxiter": 35, "ftol": 1e-4}
    )

    if res.success or np.isfinite(res.x[0]):
        _lcvx_prev_fz = res.x[:N].copy()
        return float(np.clip(res.x[0], t_min, t_max)), float(res.x[N])
    return float(np.clip(mass * (G0 + a_nom), t_min, t_max)), float(mass * (G0 + a_nom))

def aerial_mpc_step(z0: float, vz0: float, euler0: np.ndarray, omega0: np.ndarray,
                    mass: float, N: int = 12, dt: float = 0.04) -> tuple[np.ndarray, bool, float]:
    global _lcvx_prev_fz
    z_pred = z0 + vz0 * LAG_SECONDS - 0.5 * G0 * (LAG_SECONDS ** 2)
    vz_pred = vz0 - G0 * LAG_SECONDS
    eul_pred = euler0 + omega0 * LAG_SECONDS

    # 3-Axis Attitude MPC (Roll, Pitch, Yaw stabilization)
    x0 = np.array([
        eul_pred[0], eul_pred[1], eul_pred[2],
        omega0[0], omega0[1], omega0[2]
    ])

    Ad = np.eye(6)
    Ad[0, 3] = dt
    Ad[1, 4] = dt
    Ad[2, 5] = dt

    Bd = np.zeros((6, 3))
    Bd[3, 0] = dt / INERTIA_DIAG[0]
    Bd[4, 1] = dt / INERTIA_DIAG[1]
    Bd[5, 2] = dt / INERTIA_DIAG[2]

    Sx = np.zeros((6 * N, 6))
    Su = np.zeros((6 * N, 3 * N))
    Ap = np.eye(6)
    for k in range(N):
        Ap = Ad @ Ap
        Sx[6*k:6*k+6, :] = Ap
        for j in range(k + 1):
            Su[6*k:6*k+6, 3*j:3*j+3] = np.linalg.matrix_power(Ad, k - j) @ Bd

    q_diag = np.array([110.0, 520.0, 260.0, 32.0, 40.0, 22.0])
    r_diag = np.array([0.055, 0.015, 0.040])

    Q_blk = np.kron(np.eye(N), np.diag(q_diag))
    R_blk = np.kron(np.eye(N), np.diag(r_diag))

    U_att = -np.linalg.solve(Su.T @ Q_blk @ Su + R_blk, Su.T @ Q_blk @ (Sx @ x0))
    tau_cmd = U_att[:3]

    # LCVx Minimum-Fuel Powered-Descent Guidance (active on terminal descent 0.235m < z < 1.35m)
    lcvx_active = (0.235 < z_pred < 1.35 and (vz_pred < -0.45 or _lcvx_prev_fz is not None))
    if z_pred <= 0.235:
        fz_cmd = 0.0
        gamma_val = 0.0
        _lcvx_prev_fz = None
    elif lcvx_active:
        fz_cmd, gamma_val = solve_lcvx_descent(z_pred, vz_pred, mass, N=10)
    else:
        fz_cmd = 40.0
        gamma_val = 40.0
        _lcvx_prev_fz = None

    return np.array([0.0, 0.0, fz_cmd, tau_cmd[0], tau_cmd[1], tau_cmd[2]]), lcvx_active, gamma_val

reset_requested = False

def key_callback(keycode: int):
    global reset_requested
    if keycode in (ord('R'), ord('r'), 259):
        reset_requested = True

def reset_simulation():
    global omega_filt, m_rear, m_front, u_thrusters, _lcvx_prev_fz
    global airborne, has_launched, peak_landing_g, apex_z, flight_logged, last_mode, last_print_time, prev_vel_world, state_buffer
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    omega_filt = np.zeros(3)
    m_rear = TANK_INIT
    m_front = TANK_INIT
    u_thrusters = np.zeros(8)
    _lcvx_prev_fz = None
    airborne = False
    has_launched = False
    peak_landing_g = 0.0
    apex_z = 0.0
    flight_logged = False
    last_mode = ""
    last_print_time = -1.0
    prev_vel_world = np.zeros(3)
    init_state = (
        data.qpos[:3].copy(),
        data.qpos[3:7].copy(),
        data.qvel[:3].copy(),
        data.qvel[3:6].copy(),
    )
    state_buffer = deque([init_state] * DELAY_STEPS, maxlen=DELAY_STEPS)
    print("\n[RESET] Simulation, N2 tanks (100%/100%), LCVx solver, and 50ms buffer restored. Press 'R' anytime to reset.")

reset_simulation()

if __name__ == "__main__":
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 3.2
        viewer.cam.elevation = -16
        viewer.cam.azimuth = 135

        while viewer.is_running():
            if reset_requested:
                reset_requested = False
                reset_simulation()
            step_start = time.time()
            dt = model.opt.timestep

            total_mass = DRY_MASS + m_rear + m_front
            model.body_mass[1] = total_mass - np.sum(model.body_mass[2:])

            true_pos = data.qpos[:3].copy()
            true_quat = data.qpos[3:7].copy()
            true_vel = data.qvel[:3].copy()
            true_omega = data.qvel[3:6].copy()

            acc_world = (true_vel - prev_vel_world) / dt + np.array([0.0, 0.0, G0])
            prev_vel_world = true_vel.copy()
            R_wb = quat_to_rotmat(true_quat)
            acc_body = R_wb.T @ acc_world
            if has_launched and true_pos[0] > 24.0 and data.time > HOLD_SECONDS + 1.5:
                g_load = np.linalg.norm(acc_body) / G0
                if g_load > peak_landing_g:
                    peak_landing_g = g_load

            state_buffer.append((true_pos, true_quat, true_vel, true_omega))
            pos, quat, vel, omega = state_buffer[0]

            alpha_g = dt / (0.008 + dt)
            omega_filt = (1.0 - alpha_g) * omega_filt + alpha_g * omega

            euler = quat_to_euler(quat)
            yaw = euler[2]
            vx_body = np.cos(yaw) * vel[0] + np.sin(yaw) * vel[1]
            speed = np.hypot(vel[0], vel[1])

            if airborne and true_pos[2] > apex_z:
                apex_z = float(true_pos[2])

            if not airborne and not has_launched and pos[0] > 15.10 and pos[2] > 0.40:
                airborne = True
                has_launched = True
                peak_landing_g = 0.0
                apex_z = float(true_pos[2])
            elif airborne and pos[2] < 0.225 and abs(vel[2]) < 1.5:
                airborne = False
                if not flight_logged:
                    flight_logged = True
                    f_num = record_flight(
                        "LCVX_MPC", apex_z, float(true_pos[0]), peak_landing_g,
                        100.0 * m_rear / TANK_INIT, 100.0 * m_front / TANK_INIT
                    )
                    print(
                        f"[FLIGHT #{f_num} LOGGED] Peak Load = {peak_landing_g:.2f} g ({peak_landing_g * G0:.1f} m/s²) | "
                        f"Apex = {apex_z:.2f} m | Touchdown X = {true_pos[0]:.2f} m | Total Flights = {f_num}"
                    )

            wrench_des = np.zeros(6)
            wheel_torque = 0.0
            delta_f, delta_r = 0.0, 0.0

            if data.time < HOLD_SECONDS:
                mode = "HOLD_SETTLE_5S"
                _, fx_hold = ground_mpc_step(pos[1], yaw, vx_body, 0.0, total_mass)
                wheel_torque = np.clip(fx_hold * 0.055, -20.0, 20.0)
                wrench_des[:] = 0.0
            elif not airborne:
                if not has_launched:
                    mode = "GROUND_FULL_MPC"
                    delta_f, fx_cmd = ground_mpc_step(pos[1], yaw, vx_body, 14.5, total_mass)

                    if pos[0] > 11.4:
                        delta_f *= max(0.0, 1.0 - (pos[0] - 11.4) / 0.8)
                        delta_r = 0.0
                    else:
                        ratio_4ws = np.clip((speed - 5.0) / 6.0, -0.25, 0.25)
                        delta_r = np.clip(ratio_4ws * delta_f, -0.18, 0.18)

                    # Pure 4WD electric wheel drive on ground (100% N2 saved for flight/landing)
                    fx_wheels = np.clip(fx_cmd, -300.0, 560.0)
                    wheel_torque = np.clip(fx_wheels * 0.125, -35.0, 68.0)
                    wrench_des[0] = 0.0
                else:
                    mode = "GROUND_WHEEL_BRAKING"
                    delta_f, fx_brake = ground_mpc_step(pos[1], yaw, vx_body, 0.0, total_mass)
                    delta_f = np.clip(delta_f, -0.18, 0.18)
                    delta_r = 0.0
                    wheel_torque = np.clip(fx_brake * 0.08, -38.0, 0.0) if vx_body > 0.25 else 0.0
                    wrench_des[:] = 0.0
            else:
                wrench_des, lcvx_active, _ = aerial_mpc_step(pos[2], vel[2], euler, omega_filt, total_mass)
                mode = "LCVX_DESCENT_MPC" if lcvx_active else "AIRBORNE_ATT_MPC"

            u_cmd = allocate_thrusters(wrench_des, m_rear, m_front, u_thrusters)
            alpha = dt / (0.024 + dt)
            u_thrusters = (1.0 - alpha) * u_thrusters + alpha * u_cmd

            mdot_vec = MDOT_MAX * u_thrusters
            m_rear = max(0.0, m_rear - float(np.sum(mdot_vec * REAR_TANK_MASK)) * dt)
            m_front = max(0.0, m_front - float(np.sum(mdot_vec * FRONT_TANK_MASK)) * dt)

            if mode != last_mode or (data.time >= HOLD_SECONDS - 0.1 and data.time - last_print_time >= 0.25):
                if mode != last_mode:
                    header = (
                        f"\n{'TIME':>7s} | {'PHASE':<20s} | {'X (m)':>6s} {'Z (m)':>6s} {'V (m/s)':>7s} | "
                        f"{'ACCEL [ax, ay, az] (m/s²)':^27s} | {'GYRO [p, q, r] (°/s)':^23s} | {'N2 (R/F)':>9s}"
                    )
                    print(header)
                    print("-" * len(header.lstrip("\n")))
                p_deg, q_deg, r_deg = np.rad2deg(true_omega)
                print(
                    f"{data.time:6.2f}s | {mode:<20s} | {true_pos[0]:6.2f} {true_pos[2]:6.2f} {vx_body:7.1f} | "
                    f"[{acc_body[0]:+7.1f}, {acc_body[1]:+7.1f}, {acc_body[2]:+7.1f}] | "
                    f"[{p_deg:+6.1f}, {q_deg:+6.1f}, {r_deg:+6.1f}] | "
                    f"{100*m_rear/TANK_INIT:3.0f}%/{100*m_front/TANK_INIT:3.0f}%"
                )
                last_mode = mode
                last_print_time = data.time

            data.ctrl[0:4] = [delta_f, delta_f, delta_r, delta_r]
            data.ctrl[4:8] = [wheel_torque * 0.8, wheel_torque * 0.8, wheel_torque, wheel_torque]
            data.ctrl[8:16] = u_thrusters

            render_thruster_plumes(viewer, u_thrusters)
            viewer.cam.lookat[:] = true_pos
            mujoco.mj_step(model, data)
            viewer.sync()

            elapsed = time.time() - step_start
            if elapsed < dt:
                time.sleep(dt - elapsed)

    print(f"\n[SESSION END] Total Logged Flights in {FLIGHT_LOG_PATH}: {get_total_flights()}")
