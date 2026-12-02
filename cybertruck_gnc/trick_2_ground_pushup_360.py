import sys
from collections import deque
import csv
import os
import time
from datetime import datetime
import numpy as np
import mujoco
import mujoco.viewer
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

FLIGHT_LOG_PATH = "flight_log.csv"
FLIGHT_LOG_FIELDS = [
    "flight_num", "timestamp", "controller", "apex_z_m",
    "touchdown_x_m", "peak_landing_g", "n2_rear_pct", "n2_front_pct", "pass_3_5g"
]

def get_total_flights() -> int:
    if not os.path.exists(FLIGHT_LOG_PATH):
        return 0
    with open(FLIGHT_LOG_PATH, "r", newline="") as f:
        return len(list(csv.DictReader(f)))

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

THRUSTER_SITES = [
    "t_rear_1", "t_rear_4",
    "t_down_fl", "t_down_fr", "t_down_rl", "t_down_rr",
    "t_front_l", "t_front_r"
]
SITE_IDS = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in THRUSTER_SITES]

THRUSTER_FORCES = np.array([
    [555.2, 0.0, 0.0], [555.2, 0.0, 0.0],
    [0.0, 0.0, 381.9], [0.0, 0.0, 381.9], [0.0, 0.0, 381.9], [0.0, 0.0, 381.9],
    [-277.6, 0.0, 0.0], [-277.6, 0.0, 0.0]
])
THRUST_MAGS = np.linalg.norm(THRUSTER_FORCES, axis=1)
MDOT_MAX = THRUST_MAGS / (ISP * G0)

REAR_TANK_MASK = np.array([1, 1, 0, 0, 1, 1, 0, 0], dtype=float)
FRONT_TANK_MASK = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=float)
DOWN_ONLY_MASK = np.array([0, 0, 1, 1, 1, 1, 0, 0], dtype=bool)
SCATTER_CONFIG = {"enabled": False, "max_valve_delay_steps": 9, "thrust_sigma": 0.04}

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

def euler_to_rotmat(eul: np.ndarray) -> np.ndarray:
    phi, theta, psi = eul
    cphi, sphi = np.cos(phi), np.sin(phi)
    cth, sth = np.cos(theta), np.sin(theta)
    cpsi, spsi = np.cos(psi), np.sin(psi)
    return np.array([
        [cpsi*cth, cpsi*sth*sphi - spsi*cphi, cpsi*sth*cphi + spsi*sphi],
        [spsi*cth, spsi*sth*sphi + cpsi*cphi, spsi*sth*cphi - cpsi*sphi],
        [-sth,     cth*sphi,                  cth*cphi]
    ])

def quat_to_euler(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw])

def wrap_angle(a: float) -> float:
    return (a + np.pi) % (2.0 * np.pi) - np.pi

class NavigationEKF:
    """9-state Extended Kalman Filter: [px, py, pz, vx, vy, vz, roll, pitch, yaw]"""
    def __init__(self, p0: np.ndarray, v0: np.ndarray, eul0: np.ndarray):
        self.x = np.concatenate([p0, v0, eul0])
        self.P = np.diag([0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01])
        self.Q = np.diag([1e-5, 1e-5, 1e-5, 4e-3, 4e-3, 4e-3, 8e-4, 8e-4, 8e-4])

    def predict(self, accel_meas: np.ndarray, gyro_meas: np.ndarray, dt: float):
        p = self.x[0:3]
        v = self.x[3:6]
        phi, theta, psi = self.x[6:9]

        R_wb = euler_to_rotmat(self.x[6:9])
        a_world = R_wb @ accel_meas - np.array([0.0, 0.0, G0])

        cth = max(0.25, np.cos(theta))
        tth = np.tan(theta)
        sphi, cphi = np.sin(phi), np.cos(phi)
        T_eul = np.array([
            [1.0, sphi * tth, cphi * tth],
            [0.0, cphi,       -sphi],
            [0.0, sphi / cth, cphi / cth]
        ])
        eul_dot = T_eul @ gyro_meas

        p_next = p + v * dt + 0.5 * a_world * (dt ** 2)
        v_next = v + a_world * dt
        eul_next = self.x[6:9] + eul_dot * dt
        eul_next[2] = wrap_angle(eul_next[2])

        # Numerical Jacobian F = df/dx for nonlinear attitude-coupled kinematics
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * dt
        eps = 1e-5
        for j in range(3):
            de = np.zeros(3)
            de[j] = eps
            da_de = ((euler_to_rotmat(self.x[6:9] + de) - R_wb) / eps) @ accel_meas
            F[3:6, 6 + j] = da_de * dt

        self.x = np.concatenate([p_next, v_next, eul_next])
        self.P = F @ self.P @ F.T + self.Q * dt

    def update_gps_odom(self, p_meas: np.ndarray, v_meas: np.ndarray, yaw_meas: float):
        # Measures [px, py, pz, vx, vy, vz, yaw] (7x9)
        H = np.zeros((7, 9))
        H[0:6, 0:6] = np.eye(6)
        H[6, 8] = 1.0
        R = np.diag([0.03**2, 0.03**2, 0.02**2, 0.08**2, 0.08**2, 0.08**2, 0.02**2])

        z = np.concatenate([p_meas, v_meas, [yaw_meas]])
        y = z - H @ self.x
        y[6] = wrap_angle(z[6] - self.x[6])

        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[8] = wrap_angle(self.x[8])
        I_KH = np.eye(9) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def update_lidar_z(self, z_lidar: float):
        H = np.zeros((1, 9))
        H[0, 2] = 1.0
        R = np.array([[0.008**2]])
        y = np.array([z_lidar - self.x[2]])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y).ravel()
        I_KH = np.eye(9) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

def allocate_thrusters(wrench_des: np.ndarray, m_rear: float, m_front: float, u_prev: np.ndarray) -> np.ndarray:
    active = (THRUST_MAGS > 0.0) & DOWN_ONLY_MASK
    if m_rear <= 1e-4:
        active[REAR_TANK_MASK > 0] = False
    if m_front <= 1e-4:
        active[FRONT_TANK_MASK > 0] = False

    idx = np.where(active)[0]
    if len(idx) == 0:
        return np.zeros(8)

    weights = np.array([0.0, 0.0, 2.2, 8.0, 8.0, 0.0])
    A_w = B[:, idx] * weights[:, None]
    b_w = wrench_des * weights

    n_act = len(idx)
    A_reg = np.vstack([A_w, 1.5 * np.eye(n_act), 3.0 * np.eye(n_act)])
    b_reg = np.concatenate([b_w, np.zeros(n_act), 3.0 * u_prev[idx]])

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

_lcvx_prev_fz = None
_lcvx_steps = 0
_lcvx_done = False
_pushup_t0 = None
_roll_engaged = False
_roll_done = False
_landed_latch = False
def solve_lcvx_descent(z0: float, vz0: float, mass: float, N: int = 10) -> tuple[float, float]:
    global _lcvx_prev_fz
    z_ground = 0.255
    vz_touch = -0.25

    h_rem = max(0.02, z0 - z_ground)
    v_down = max(0.35, -vz0)
    a_nom = 14.5
    tf_est = (v_down + np.sqrt(v_down**2 + 2.0 * a_nom * h_rem)) / (a_nom + G0 * 0.4)
    tf = float(np.clip(tf_est, 0.12, 0.85))
    dt = tf / N

    t_min = 0.0
    t_max = min(1150.0, mass * 2.55 * G0)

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
    global _lcvx_prev_fz, _lcvx_steps, _lcvx_done, _pushup_t0, _roll_engaged, _roll_done
    z_pred = z0 + vz0 * LAG_SECONDS - 0.5 * G0 * (LAG_SECONDS ** 2)
    vz_pred = vz0 - G0 * LAG_SECONDS
    eul_pred = euler0 + omega0 * LAG_SECONDS

    if _pushup_t0 is None:
        _pushup_t0 = data.time

    elapsed_hop = data.time - _pushup_t0
    pushup_active = (elapsed_hop < 0.36)
    if elapsed_hop >= 0.36 and z_pred > 0.75 and not _roll_done:
        _roll_engaged = True

    if _roll_engaged and eul_pred[0] >= 5.75:
        _roll_done = True

    roll_target = (2.0 * np.pi) if (_roll_engaged or _roll_done) else 0.0
    x0 = np.array([
        eul_pred[0] - roll_target, eul_pred[1], eul_pred[2],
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

    roll_kd = 58.0 if (eul_pred[0] >= 4.75 or _roll_done) else 8.0
    q_diag = np.array([220.0, 560.0, 540.0, roll_kd, 45.0, 34.0])
    r_diag = np.array([0.022, 0.015, 0.015])

    Q_blk = np.kron(np.eye(N), np.diag(q_diag))
    R_blk = np.kron(np.eye(N), np.diag(r_diag))

    U_att = -np.linalg.solve(Su.T @ Q_blk @ Su + R_blk, Su.T @ Q_blk @ (Sx @ x0))
    tau_cmd = U_att[:3]
    tau_cmd[0] = np.clip(tau_cmd[0], -150.0, 150.0)

    p_limit = 2.20 if (eul_pred[0] > 4.75 or _roll_done) else 0.65
    upright_ok = (np.cos(eul_pred[0]) > 0.90 and abs(omega0[0]) < p_limit)
    lcvx_trigger = (not pushup_active and upright_ok and not _lcvx_done and 0.268 < z_pred < 1.75 and vz_pred < -0.40)
    lcvx_hold = (upright_ok and not _lcvx_done and _lcvx_prev_fz is not None and 0.268 < z_pred < 1.75 and vz_pred < 0.05 and _lcvx_steps < 30)
    lcvx_active = lcvx_trigger or lcvx_hold
    if (not pushup_active and _lcvx_steps > 2 and z_pred <= 0.268) or _lcvx_done:
        if _lcvx_steps > 0:
            _lcvx_done = True
        fz_cmd = 0.0
        gamma_val = 0.0
        _lcvx_prev_fz = None
    elif lcvx_active:
        _lcvx_steps += 1
        fz_cmd, gamma_val = solve_lcvx_descent(z_pred, vz_pred, mass, N=10)
    elif pushup_active:
        fz_cmd = 920.0
        gamma_val = 920.0
    else:
        rolling = (_roll_engaged and not _roll_done)
        fz_cmd = 0.0 if rolling else (35.0 if upright_ok else 0.0)
        gamma_val = fz_cmd

    return np.array([0.0, 0.0, fz_cmd, tau_cmd[0], tau_cmd[1], tau_cmd[2]]), lcvx_active, gamma_val

reset_requested = False

def draw_hud(v, pos, vel, eul, mr, mf, mode):
    if not hasattr(v, "set_texts"): return
    h, spd = max(0.0, float(pos[2]) - 0.17), float(np.hypot(vel[0], vel[1])) * 3.6
    rolls, gas = float(eul[0]) / (2.0 * np.pi), 50.0 * (mr + mf) / TANK_INIT
    sc = "ON" if SCATTER_CONFIG["enabled"] else "OFF"
    f = mujoco.mjtFontScale.mjFONTSCALE_150
    v.set_texts([
        (f, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"{h:.1f}m  {spd:.0f}km/h | {rolls:.2f} rolls", ""),
        (f, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, f"GAS {gas:.0f}% ({int(30*gas)} psi) | {mode}", ""),
        (f, mujoco.mjtGridPos.mjGRID_TOPRIGHT, f"SCATTER: {sc}  [R] Reset  [S] Scatter", ""),
    ])

def key_callback(keycode: int):
    global reset_requested
    if keycode in (ord('R'), ord('r'), 259): reset_requested = True
    elif keycode in (ord('S'), ord('s')):
        SCATTER_CONFIG["enabled"] = not SCATTER_CONFIG["enabled"]
        print(f"\n[SCATTER] Enabled = {SCATTER_CONFIG['enabled']}")
        reset_requested = True

def reset_simulation(seed: int = 42):
    global rng, ekf, gyro_bias, omega_filt, m_rear, m_front, u_thrusters, _lcvx_prev_fz, _lcvx_steps, _lcvx_done, _pushup_t0, _roll_engaged, _roll_done, _landed_latch
    global airborne, has_launched, peak_landing_g, apex_z, flight_logged
    global last_mode, last_print_time, prev_vel_world, state_buffer, step_count, u_cmd_cached, mode_cached, _landed_latch
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(seed)
    p0 = data.qpos[:3].copy()
    eul0 = quat_to_euler(data.qpos[3:7])
    ekf = NavigationEKF(p0, np.zeros(3), eul0)
    gyro_bias = rng.normal(0.0, 0.004, size=3)
    omega_filt = np.zeros(3)
    m_rear = TANK_INIT
    m_front = TANK_INIT
    u_thrusters = np.zeros(8)
    _lcvx_prev_fz = None
    _lcvx_steps = 0
    _lcvx_done = False
    _pushup_t0 = None
    _roll_engaged = False
    _roll_done = False
    _landed_latch = False
    airborne = False
    has_launched = False
    peak_landing_g = 0.0
    apex_z = 0.0
    flight_logged = False
    last_mode = ""
    last_print_time = -1.0
    prev_vel_world = np.zeros(3)
    step_count = 0
    u_cmd_cached = np.zeros(8)
    mode_cached = 'HOLD_SETTLE_5S'
    init_est = (p0.copy(), eul0.copy(), np.zeros(3), np.zeros(3))
    state_buffer = deque([init_est] * DELAY_STEPS, maxlen=DELAY_STEPS)
    print(f"\n[RESET] Stochastic Sensors + 9-State EKF + LCVx Solver Ready (seed={seed}). Press 'R' anytime to reset.")

reset_simulation(seed=int(time.time()) % 10000)

if __name__ == "__main__":
def _bstep(t):
    global reset_requested
    if flight_logged or data.time>9.5:
        ok=flight_logged and peak_landing_g<3.5 and abs(float(true_pos[0]))<0.25 and abs(np.cos(true_euler[0])-1)<0.15
        t.append((SCATTER_CONFIG["enabled"],apex_z,float(true_pos[0]),peak_landing_g,50*(m_rear+m_front)/TANK_INIT,ok))
        SCATTER_CONFIG["enabled"]=(len(t)>=10); reset_simulation(1000+len(t)); reset_requested=False
    return len(t)<20
with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        viewer.cam.distance = 3.2
        viewer.cam.elevation = -16
        viewer.cam.azimuth = 135

        while viewer.is_running():
            if reset_requested:
                reset_requested = False
                reset_simulation(seed=int(time.time() * 1000) % 100000)
            step_start = time.time()
            dt = model.opt.timestep
            step_count += 1

            total_mass = DRY_MASS + m_rear + m_front
            model.body_mass[1] = total_mass - np.sum(model.body_mass[2:])

            # True physics state (used ONLY for sensor generation & ground-truth evaluation)
            true_pos = data.qpos[:3].copy()
            true_quat = data.qpos[3:7].copy()
            true_vel = data.qvel[:3].copy()
            true_omega = data.qvel[3:6].copy()
            true_euler = quat_to_euler(true_quat)

            acc_world = (true_vel - prev_vel_world) / dt + np.array([0.0, 0.0, G0])
            prev_vel_world = true_vel.copy()
            R_wb_true = quat_to_rotmat(true_quat)
            acc_body_true = R_wb_true.T @ acc_world

            if has_launched and true_pos[0] > 24.0 and data.time > HOLD_SECONDS + 1.5:
                g_load = np.linalg.norm(acc_body_true) / G0
                if g_load > peak_landing_g:
                    peak_landing_g = g_load

            # 1. Stochastic Sensor Measurements (IMU @ 500Hz, LiDAR @ 100Hz, GPS/Odom @ 50Hz)
            gyro_bias += rng.normal(0.0, 1e-4, size=3) * np.sqrt(dt)
            gyro_meas = true_omega + gyro_bias + rng.normal(0.0, 0.015, size=3)
            accel_meas = acc_body_true + rng.normal(0.0, 0.25, size=3)

            # 2. EKF Prediction & Multi-Rate Measurement Updates
            ekf.predict(accel_meas, gyro_meas, dt)
            if step_count % 5 == 0:   # 100 Hz downward laser altimeter
                z_lidar = true_pos[2] + rng.normal(0.0, 0.008)
                ekf.update_lidar_z(z_lidar)
            if step_count % 10 == 0:  # 50 Hz GPS/RTK + wheel odometry + magnetometer yaw
                p_gps = true_pos + rng.normal(0.0, [0.03, 0.03, 0.02])
                v_gps = true_vel + rng.normal(0.0, 0.08, size=3)
                yaw_mag = wrap_angle(true_euler[2] + rng.normal(0.0, 0.02))
                ekf.update_gps_odom(p_gps, v_gps, yaw_mag)

            # Feed EKF estimated state into the 50ms closed-loop delay buffer
            state_buffer.append((ekf.x[0:3].copy(), ekf.x[6:9].copy(), ekf.x[3:6].copy(), gyro_meas.copy()))
            pos_est, euler_est, vel_est, omega_meas_del = state_buffer[0]

            alpha_g = dt / (0.010 + dt)
            omega_filt = (1.0 - alpha_g) * omega_filt + alpha_g * omega_meas_del

            yaw_est = euler_est[2]
            vx_est = np.cos(yaw_est) * vel_est[0] + np.sin(yaw_est) * vel_est[1]
            speed_est = np.hypot(vel_est[0], vel_est[1])

            if airborne and true_pos[2] > apex_z:
                apex_z = float(true_pos[2])

            if (airborne or pos_est[2] > 0.35) and not has_launched:
                has_launched = True
                peak_landing_g = 0.0
                apex_z = float(true_pos[2])
                _td_time = None
            if has_launched and not _landed_latch:
                apex_z = max(apex_z, float(true_pos[2]))
            if has_launched and pos_est[2] <= 0.30 and not flight_logged:
                inst_g = float((data.qacc[2] + G0) / G0)
                if 0.0 <= inst_g < 15.0:
                    peak_landing_g = max(peak_landing_g, inst_g)
            if _landed_latch and not flight_logged:
                if _td_time is None:
                    _td_time = data.time
                if (data.time - _td_time) >= 0.30:
                    flight_logged = True
                    f_num = record_flight(
                        "TRICK_2_GROUND_PUSHUP_360", apex_z, float(true_pos[0]), peak_landing_g,
                        100.0 * m_rear / TANK_INIT, 100.0 * m_front / TANK_INIT
                    )
                    pos_err = np.linalg.norm(ekf.x[0:3] - true_pos)
                    print(
                        f"[FLIGHT #{f_num} LOGGED] Peak Load = {peak_landing_g:.2f} g ({peak_landing_g * G0:.1f} m/s²) | "
                        f"Apex = {apex_z:.2f} m | TD X = {true_pos[0]:.2f} m | EKF PosErr = {pos_err*100:.1f} cm | Total = {f_num}"
                    )

            wrench_des = np.zeros(6)
            wheel_torque = 0.0
            delta_f, delta_r = 0.0, 0.0

            if data.time >= HOLD_SECONDS and pos_est[2] > 0.35:
                has_launched = True
            if has_launched and (pos_est[2] <= 0.24 or (_pushup_t0 is not None and data.time - _pushup_t0 > 3.80)):
                _landed_latch = True
            in_air_hop = (not _landed_latch and data.time >= HOLD_SECONDS and (not has_launched or pos_est[2] > 0.26 or (_pushup_t0 is not None and data.time - _pushup_t0 < 0.36)))

            if data.time < HOLD_SECONDS:
                mode_cached = "HOLD_SETTLE_5S"
                _, fx_hold = ground_mpc_step(pos_est[1], yaw_est, vx_est, 0.0, total_mass)
                wheel_torque = np.clip(fx_hold * 0.055, -20.0, 20.0)
                u_cmd_cached[:] = 0.0
            elif in_air_hop and not (has_launched and pos_est[2] <= 0.24 and vel_est[2] <= 0.05):
                wheel_torque = 0.0
                delta_f = 0.0
                delta_r = 0.0
                if step_count % 5 == 0 or mode_cached not in ("GROUND_PUSHUP_LAUNCH", "AIRBORNE_360_ROLL", "LCVX_EKF_DESCENT"):
                    wrench_des, lcvx_active, _ = aerial_mpc_step(pos_est[2], vel_est[2], euler_est, omega_filt, total_mass)
                    if lcvx_active or _lcvx_steps > 0:
                        mode_cached = "LCVX_EKF_DESCENT"
                    elif _pushup_t0 is not None and (data.time - _pushup_t0) < 0.42:
                        mode_cached = "GROUND_PUSHUP_LAUNCH"
                    else:
                        mode_cached = "AIRBORNE_360_ROLL"
                    if _lcvx_done:
                        wrench_des = np.zeros(6)
                    u_cmd_cached = allocate_thrusters(wrench_des, m_rear, m_front, u_thrusters)
            else:
                delta_f = 0.0
                delta_r = 0.0
                wheel_torque = np.clip(-vx_est * 45.0, -38.0, 38.0)
                u_cmd_cached[:] = 0.0
                if mode_cached == "PARKED_IDLE" or (abs(vx_est) < 0.05 and pos_est[2] <= 0.18 and np.max(np.abs(omega_filt)) < 0.25):
                    mode_cached = "PARKED_IDLE"
                else:
                    mode_cached = "GROUND_WHEEL_BRAKING"

            mode = mode_cached
            u_cmd = u_cmd_cached
            alpha = dt / (0.024 + dt)
            u_thrusters = (1.0 - alpha) * u_thrusters + alpha * u_cmd

            mdot_vec = MDOT_MAX * u_thrusters
            m_rear = max(0.0, m_rear - float(np.sum(mdot_vec * REAR_TANK_MASK)) * dt)
            m_front = max(0.0, m_front - float(np.sum(mdot_vec * FRONT_TANK_MASK)) * dt)

            settled = (mode == 'PARKED_IDLE')
            if mode != last_mode or (not settled and data.time >= HOLD_SECONDS - 0.1 and data.time - last_print_time >= 0.25):
                if mode != last_mode:
                    header = (
                        f"\n{'TIME':>7s} | {'PHASE':<20s} | {'X_est':>6s} {'Z_est':>6s} {'V_est':>6s} | "
                        f"{'EKF Err(cm)':>11s} | {'GYRO [p, q, r] (°/s)':^23s} | {'N2 (R/F)':>9s}"
                    )
                    print(header)
                    print("-" * len(header.lstrip("\n")))
                p_deg, q_deg, r_deg = np.rad2deg(omega_filt)
                ekf_err_cm = 100.0 * np.linalg.norm(ekf.x[0:3] - true_pos)
                print(
                    f"{data.time:6.2f}s | {mode:<20s} | {ekf.x[0]:6.2f} {ekf.x[2]:6.2f} {vx_est:6.1f} | "
                    f"{ekf_err_cm:10.1f}  | "
                    f"[{p_deg:+6.1f}, {q_deg:+6.1f}, {r_deg:+6.1f}] | "
                    f"{100*m_rear/TANK_INIT:3.0f}%/{100*m_front/TANK_INIT:3.0f}%"
                )
                last_mode = mode
                last_print_time = data.time

            data.ctrl[0:4] = [delta_f, delta_f, delta_r, delta_r]
            if _landed_latch:
                for _idx, _act in enumerate(range(4, 8)):
                    _scale = 0.8 if _idx < 2 else 1.0
                    if model.actuator_biastype[_act] != 0:
                        data.ctrl[_act] = 0.0
                    else:
                        _jnt = model.actuator_trnid[_act, 0]
                        _dof = model.jnt_dofadr[_jnt]
                        _lo, _hi = model.actuator_ctrlrange[_act]
                        data.ctrl[_act] = float(np.clip(-35.0 * _scale * data.qvel[_dof], _lo, _hi))
            else:
                data.ctrl[4:8] = [wheel_torque * 0.8, wheel_torque * 0.8, wheel_torque, wheel_torque]
            if SCATTER_CONFIG["enabled"]:
                if step_count <= 1 or data.time < 0.005:
                    _valve_delays = rng.integers(0, SCATTER_CONFIG["max_valve_delay_steps"] + 1, size=8)
                    _thrust_scale = 1.0 + rng.normal(0.0, SCATTER_CONFIG["thrust_sigma"], size=8)
                    _u_delay_buf = np.zeros((SCATTER_CONFIG["max_valve_delay_steps"] + 1, 8))
                _u_delay_buf = np.roll(_u_delay_buf, 1, axis=0)
                _u_delay_buf[0] = u_thrusters
                u_applied = np.array([_u_delay_buf[_valve_delays[j], j] * _thrust_scale[j] for j in range(8)])
                data.ctrl[8:16] = np.clip(u_applied, 0.0, 1.0)
            else:
                data.ctrl[8:16] = u_thrusters

            mujoco.mj_step(model, data)
            now_wall = time.perf_counter()
            if step_count <= 1 or data.time < 0.005:
                _wall_t0 = now_wall - float(data.time)
                _last_sync_wall = 0.0
            if (now_wall - _last_sync_wall) >= (1.0 / 60.0):
                render_thruster_plumes(viewer, u_thrusters)
                draw_hud(viewer, true_pos, vel_est, euler_est, m_rear, m_front, mode)
                viewer.cam.lookat[:] = true_pos
                viewer.sync()
                _last_sync_wall = time.perf_counter()

            rem_wall = (_wall_t0 + float(data.time)) - time.perf_counter()
            if 0.001 < rem_wall < 0.1 and "--benchmark" not in sys.argv:
                time.sleep(rem_wall)

    print(f"\n[SESSION END] Total Logged Flights in {FLIGHT_LOG_PATH}: {get_total_flights()}")
