from collections import deque
import math
import mujoco
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize

from tower_controller import DIVERT_PAD_XY, HOVER_TARGET

# ============================================================================
# 1:20 Starship Vehicle, Propulsion & Flight Control Constants
# ============================================================================
G0 = 9.80665

M_PROP_INIT = 6.80               # Initial N2O + Ethanol propellant mass (kg)
ISP_NOM = 230.0                  # Nominal sea-level Isp at 100% chamber pressure (s)
I_XY_BASE = 8.60                 # Initial transverse moment of inertia (kg*m^2)

THRUST_MAX = 520.0               # Regulated 100% thrust (N)
THRUST_MIN = 0.40 * THRUST_MAX   # 40% pintle/cavitating-venturi deep-throttle floor (168 N)
VALVE_DELAY_S = 0.012            # 12 ms fast pintle-servo + low-volume manifold dead-time
TAU_CHAMBER_S = 0.018            # 18 ms first-order chamber pressure time constant

TVC_MAX_RAD = 0.2618  # +-15.0 deg linear TVC
TVC_SLEW_RATE = math.radians(220.0)  # 220 deg/s electro-hydraulic gimbal rate
L_TVC = 0.863333                     # Initial thrust site distance below CoM in XML (m)
PIN_OFFSET_Z = 0.38697               # pin_center_site z-offset above CoM in XML (m)

FLIP_START_PIN_Z = 96.0              # Aero + RCS pre-ignition pitch-up altitude (m)
IGNITION_PIN_Z = 84.0                # Main engine MPV open altitude (once tilt <= 65 deg)
GATE_PIN_Z = 4.45                    # Overhead entry-gate pin height safely above arms (m)
CATCH_YAW_RAD = 0.000000
FLAP_PARK_CTRL = [0.0, 0.0, 0.0, 0.0]

DT_SIM = 0.002                       # 500 Hz physics & inner attitude loop
OUTER_SUBSTEPS = 25                  # 20 Hz outer LCVx guidance loop (0.05 s)


# ============================================================================
# Quaternion & Rotation Math Utilities
# ============================================================================
def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ])


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rv))
    if ang < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = rv / ang
    return np.array([math.cos(0.5 * ang), *(ax * math.sin(0.5 * ang))])


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def thrust_vec_to_quat(f_world: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(f_world))
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])
    z_b = f_world / norm
    z_w = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z_w, z_b)
    dot = float(np.clip(np.dot(z_w, z_b), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0]) if dot > 0.0 else np.array([0.0, 1.0, 0.0, 0.0])
    return rotvec_to_quat((cross / np.linalg.norm(cross)) * math.acos(dot))


def belly_vec_to_quat(aero_up_world: np.ndarray) -> np.ndarray:
    """Aligns windward belly (-X_b) with desired upward aerodynamic drag vector."""
    n_up = aero_up_world / max(float(np.linalg.norm(aero_up_world)), 1e-6)
    x_b = -n_up
    nose_ref = np.array([1.0, 0.0, 0.0])
    z_b = nose_ref - float(np.dot(nose_ref, x_b)) * x_b
    z_norm = float(np.linalg.norm(z_b))
    z_b = z_b / z_norm if z_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    y_b = np.cross(z_b, x_b)
    return rotmat_to_quat(np.column_stack([x_b, y_b, z_b]))


def update_vehicle_mass_inertia(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ship_body_id: int,
    mass: float,
    inertia: np.ndarray,
) -> None:
    """Updates body mass/inertia and refreshes MuJoCo constants without resetting qpos."""
    qpos_buf = data.qpos.copy()
    qvel_buf = data.qvel.copy()
    act_buf = data.act.copy() if model.na > 0 else None
    ctrl_buf = data.ctrl.copy()
    xfrc_buf = data.xfrc_applied.copy()
    time_buf = float(data.time)

    model.body_mass[ship_body_id] = mass
    model.body_inertia[ship_body_id] = inertia
    mujoco.mj_setConst(model, data)

    data.qpos[:] = qpos_buf
    data.qvel[:] = qvel_buf
    if act_buf is not None:
        data.act[:] = act_buf
    data.ctrl[:] = ctrl_buf
    data.xfrc_applied[:] = xfrc_buf
    data.time = time_buf


# ============================================================================
# Exhaust Plume Controller
# ============================================================================
class ExhaustPlumeController:
    """Permanently hides outer exhaust sheath while modulating center Mach diamonds with thrust."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.outer_geoms: list[int] = []
        self.outer_sites: list[int] = []
        self.center_geoms: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        self.center_sites: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        self.plume_actuators: list[int] = []

        all_keywords = ("plume", "flame", "exhaust", "jet", "diamond", "mach", "shock", "disk", "glow")
        center_keywords = ("center", "centre", "inner", "core", "diamond", "mach", "shock", "disk")
        nozzle_keywords = ("nozzle", "tvc", "engine", "plume")
        node_shapes = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)}

        ambiguous_geoms: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for gid in range(model.ngeom):
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or "").lower()
            alpha = float(model.geom_rgba[gid, 3])
            is_named = any(k in name for k in all_keywords)
            is_nozzle_glow = any(k in bname for k in nozzle_keywords) and 0.0 < alpha < 0.99
            if not (is_named or is_nozzle_glow):
                continue

            gtype = int(model.geom_type[gid])
            rgba = model.geom_rgba[gid].copy()
            size = model.geom_size[gid].copy()

            if "outer" in name:
                self.outer_geoms.append(gid)
            elif any(k in name for k in center_keywords) or gtype in node_shapes:
                self.center_geoms.append((gid, gtype, rgba, size))
            else:
                ambiguous_geoms.append((gid, gtype, rgba, size))

        if len(ambiguous_geoms) > 1:
            ambiguous_geoms.sort(key=lambda item: float(item[3][0]))
            self.center_geoms.append(ambiguous_geoms[0])
            for gid, _, _, _ in ambiguous_geoms[1:]:
                self.outer_geoms.append(gid)
        elif len(ambiguous_geoms) == 1:
            if self.center_geoms:
                self.outer_geoms.append(ambiguous_geoms[0][0])
            else:
                self.center_geoms.append(ambiguous_geoms[0])

        ambiguous_sites: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for sid in range(model.nsite):
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid) or "").lower()
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.site_bodyid[sid]) or "").lower()
            alpha = float(model.site_rgba[sid, 3])
            is_named = any(k in name for k in all_keywords)
            is_nozzle_glow = any(k in bname for k in nozzle_keywords) and 0.0 < alpha < 0.99
            if not (is_named or is_nozzle_glow):
                continue

            stype = int(model.site_type[sid])
            rgba = model.site_rgba[sid].copy()
            size = model.site_size[sid].copy()

            if "outer" in name:
                self.outer_sites.append(sid)
            elif any(k in name for k in center_keywords) or stype in node_shapes:
                self.center_sites.append((sid, stype, rgba, size))
            else:
                ambiguous_sites.append((sid, stype, rgba, size))

        if len(ambiguous_sites) > 1:
            ambiguous_sites.sort(key=lambda item: float(item[3][0]))
            self.center_sites.append(ambiguous_sites[0])
            for sid, _, _, _ in ambiguous_sites[1:]:
                self.outer_sites.append(sid)
        elif len(ambiguous_sites) == 1:
            if self.center_sites:
                self.outer_sites.append(ambiguous_sites[0][0])
            else:
                self.center_sites.append(ambiguous_sites[0])

        for aid in range(8, model.nu):
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or "").lower()
            if any(k in name for k in (*all_keywords, "thrust")):
                self.plume_actuators.append(aid)

        self._hide_outer()

    def _hide_outer(self) -> None:
        for gid in self.outer_geoms:
            self.model.geom_rgba[gid, 3] = 0.0
            self.model.geom_size[gid] = 1e-5
        for sid in self.outer_sites:
            self.model.site_rgba[sid, 3] = 0.0
            self.model.site_size[sid] = 1e-5

    def _scale_size(self, gtype: int, orig_size: np.ndarray, throttle: float) -> np.ndarray:
        scaled = orig_size.copy()
        if gtype in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
            scaled *= 0.65 + 0.35 * throttle
        else:
            scaled[-1] *= 0.55 + 0.45 * throttle
        return scaled

    def update(self, data: mujoco.MjData, thrust_actual: float = 0.0, thrust_max: float = THRUST_MAX) -> None:
        self._hide_outer()

        if thrust_actual <= 1.0:
            for gid, _, orig_rgba, orig_size in self.center_geoms:
                self.model.geom_rgba[gid] = orig_rgba
                self.model.geom_rgba[gid, 3] = 0.0
                self.model.geom_size[gid] = orig_size * 0.01
            for sid, _, orig_rgba, orig_size in self.center_sites:
                self.model.site_rgba[sid] = orig_rgba
                self.model.site_rgba[sid, 3] = 0.0
                self.model.site_size[sid] = orig_size * 0.01
            for aid in self.plume_actuators:
                data.ctrl[aid] = 0.0
            return

        throttle = float(np.clip(thrust_actual / max(thrust_max, 1e-6), 0.0, 1.0))
        alpha_scale = 0.45 + 0.55 * throttle

        for gid, gtype, orig_rgba, orig_size in self.center_geoms:
            self.model.geom_rgba[gid] = orig_rgba
            self.model.geom_rgba[gid, 3] = orig_rgba[3] * alpha_scale
            self.model.geom_size[gid] = self._scale_size(gtype, orig_size, throttle)

        for sid, stype, orig_rgba, orig_size in self.center_sites:
            self.model.site_rgba[sid] = orig_rgba
            self.model.site_rgba[sid, 3] = orig_rgba[3] * alpha_scale
            self.model.site_size[sid] = self._scale_size(stype, orig_size, throttle)

        for aid in self.plume_actuators:
            data.ctrl[aid] = throttle


# ============================================================================
# Regulated Pressure-Fed N2O / Ethanol Propulsion Model
# ============================================================================
class RegulatedN2OEthanolEngine:
    def __init__(
        self,
        thrust_max: float = THRUST_MAX,
        thrust_min: float = THRUST_MIN,
        isp_nom: float = ISP_NOM,
        m_prop_init: float = M_PROP_INIT,
        valve_delay: float = VALVE_DELAY_S,
        tau_chamber: float = TAU_CHAMBER_S,
        dt: float = DT_SIM,
    ):
        self.thrust_max = thrust_max
        self.thrust_min = thrust_min
        self.isp_nom = isp_nom
        self.m_prop_init = m_prop_init
        self.tau_chamber = tau_chamber
        self.dt = dt
        self.delay_steps = max(1, int(round(valve_delay / dt)))
        self.reset()

    def reset(self) -> None:
        self.m_prop = self.m_prop_init
        self.thrust_actual = 0.0
        self.cmd_buffer: deque[float] = deque([0.0] * self.delay_steps, maxlen=self.delay_steps)

    def cutoff(self) -> None:
        self.thrust_actual = 0.0
        self.cmd_buffer.clear()
        self.cmd_buffer.extend([0.0] * self.delay_steps)

    def current_isp(self, thrust: float) -> float:
        throttle = float(np.clip(thrust / max(self.thrust_max, 1e-6), 0.0, 1.0))
        return self.isp_nom * (1.0 - 0.145 * ((1.0 - throttle) ** 2))

    def step(self, thrust_cmd: float, lit: bool) -> tuple[float, float, float]:
        if not lit or self.m_prop <= 0.0:
            target = 0.0
        else:
            target = float(np.clip(thrust_cmd, self.thrust_min, self.thrust_max))

        self.cmd_buffer.append(target)
        delayed_cmd = self.cmd_buffer[0]

        alpha = self.dt / (self.tau_chamber + self.dt)
        self.thrust_actual += alpha * (delayed_cmd - self.thrust_actual)

        if self.m_prop <= 0.0:
            self.thrust_actual = 0.0

        isp = self.current_isp(self.thrust_actual)
        if self.thrust_actual > 1e-3:
            mdot = self.thrust_actual / (isp * G0)
            self.m_prop = max(0.0, self.m_prop - mdot * self.dt)

        return self.thrust_actual, isp, self.m_prop


# ============================================================================
# Simulated Sensor Suite & 15-State Error-State EKF
# ============================================================================
class SimulatedSensorSuite:
    def __init__(self, dt: float = DT_SIM, gps_delay_s: float = 0.040):
        self.dt = dt
        self.gps_delay_s = gps_delay_s
        self.gps_delay_steps = max(1, int(round(gps_delay_s / dt)))
        self.reset(np.random.default_rng(0))

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.gyro_biases = rng.normal(0.0, 0.008, size=(3, 3))
        self.accel_biases = rng.normal(0.0, 0.06, size=(3, 3))
        self.gps_buffer: deque[tuple[np.ndarray, np.ndarray, float]] = deque(
            maxlen=self.gps_delay_steps + 1
        )

    def read_imu_voted(self, specific_force_b: np.ndarray, omega_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.gyro_biases += self.rng.normal(0.0, 1e-4 * math.sqrt(self.dt), size=(3, 3))
        self.accel_biases += self.rng.normal(0.0, 1e-3 * math.sqrt(self.dt), size=(3, 3))

        acc_meas = specific_force_b[None, :] + self.accel_biases + self.rng.normal(0.0, 0.08, size=(3, 3))
        gyro_meas = omega_b[None, :] + self.gyro_biases + self.rng.normal(0.0, 0.005, size=(3, 3))
        return np.median(acc_meas, axis=0), np.median(gyro_meas, axis=0)

    def push_truth(self, pos_com: np.ndarray, vel_com: np.ndarray, q_true: np.ndarray) -> None:
        R = quat_to_rotmat(q_true)
        yaw_true = math.atan2(float(R[1, 1]), float(R[0, 1]))
        self.gps_buffer.append((pos_com.copy(), vel_com.copy(), yaw_true))

    def read_rtk_gps(self) -> tuple[np.ndarray, np.ndarray, float]:
        p_del, v_del, yaw_del = self.gps_buffer[0]
        p_meas = p_del + self.rng.normal(0.0, 0.015, size=3)
        v_meas = v_del + self.rng.normal(0.0, 0.030, size=3)
        yaw_meas = wrap_pi(yaw_del + float(self.rng.normal(0.0, math.radians(0.4))))
        return p_meas, v_meas, yaw_meas

    def read_radar_altimeter(self, z_com: float, vz: float) -> tuple[float, float]:
        z_meas = z_com + float(self.rng.normal(0.0, 0.025))
        vz_meas = vz + float(self.rng.normal(0.0, 0.040))
        return z_meas, vz_meas


class ShadowESEKF:
    def __init__(self, dt: float = DT_SIM):
        self.dt = dt
        self.Q_d = np.diag([
            1e-6, 1e-6, 1e-6,
            1e-4, 1e-4, 1e-4,
            2e-6, 2e-6, 2e-6,
            1e-6, 1e-6, 1e-6,
            1e-8, 1e-8, 1e-8,
        ])

    def reset(self, pos_init: np.ndarray, vel_init: np.ndarray, q_init: np.ndarray) -> None:
        self.p = pos_init.copy()
        self.v = vel_init.copy()
        self.q = q_init.copy()
        self.b_a = np.zeros(3)
        self.b_g = np.zeros(3)
        self.P = np.diag([
            0.05**2, 0.05**2, 0.05**2,
            0.08**2, 0.08**2, 0.08**2,
            0.03**2, 0.03**2, 0.03**2,
            0.10**2, 0.10**2, 0.10**2,
            0.02**2, 0.02**2, 0.02**2,
        ])

    def predict(self, acc_imu: np.ndarray, gyro_imu: np.ndarray) -> None:
        dt = self.dt
        acc_c = acc_imu - self.b_a
        omega_c = gyro_imu - self.b_g

        self.q = quat_mul(self.q, rotvec_to_quat(omega_c * dt))
        self.q /= float(np.linalg.norm(self.q))
        R = quat_to_rotmat(self.q)

        acc_w = R @ acc_c + np.array([0.0, 0.0, -G0])
        self.p = self.p + self.v * dt + 0.5 * acc_w * (dt ** 2)
        self.v = self.v + acc_w * dt

        F = np.zeros((15, 15))
        F[0:3, 3:6] = np.eye(3)
        F[3:6, 6:9] = -R @ skew(acc_c)
        F[3:6, 9:12] = -R
        F[6:9, 6:9] = -skew(omega_c)
        F[6:9, 12:15] = -np.eye(3)

        Phi = np.eye(15) + F * dt
        self.P = Phi @ self.P @ Phi.T + self.Q_d

    def _inject_and_update(self, H: np.ndarray, R_meas: np.ndarray, residual: np.ndarray) -> None:
        S = H @ self.P @ H.T + R_meas
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ residual

        self.p += dx[0:3]
        self.v += dx[3:6]
        self.q = quat_mul(self.q, rotvec_to_quat(dx[6:9]))
        self.q /= float(np.linalg.norm(self.q))
        self.b_a += dx[9:12]
        self.b_g += dx[12:15]

        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T

    def update_gps_and_heading(
        self, p_gps: np.ndarray, v_gps: np.ndarray, yaw_gps: float, delay_s: float = 0.040
    ) -> None:
        p_aligned = p_gps + v_gps * delay_s
        R_est = quat_to_rotmat(self.q)
        denom = float(R_est[0, 1] ** 2 + R_est[1, 1] ** 2)

        if denom > 0.15:
            yaw_est = math.atan2(float(R_est[1, 1]), float(R_est[0, 1]))
            yaw_res = wrap_pi(yaw_gps - yaw_est)
            dR01 = np.array([R_est[0, 2], 0.0, -R_est[0, 0]])
            dR11 = np.array([R_est[1, 2], 0.0, -R_est[1, 0]])
            H = np.zeros((7, 15))
            H[0:3, 0:3] = np.eye(3)
            H[3:6, 3:6] = np.eye(3)
            H[6, 6:9] = (R_est[0, 1] * dR11 - R_est[1, 1] * dR01) / denom
            R_meas = np.diag([
                0.02**2, 0.02**2, 0.025**2,
                0.04**2, 0.04**2, 0.04**2,
                math.radians(0.5) ** 2,
            ])
            res = np.concatenate([p_aligned - self.p, v_gps - self.v, [yaw_res]])
        else:
            H = np.zeros((6, 15))
            H[0:3, 0:3] = np.eye(3)
            H[3:6, 3:6] = np.eye(3)
            R_meas = np.diag([
                0.02**2, 0.02**2, 0.025**2,
                0.04**2, 0.04**2, 0.04**2,
            ])
            res = np.concatenate([p_aligned - self.p, v_gps - self.v])

        self._inject_and_update(H, R_meas, res)

    def update_radar(self, z_rad: float, vz_rad: float) -> None:
        H = np.zeros((2, 15))
        H[0, 2] = 1.0
        H[1, 5] = 1.0
        R_meas = np.diag([0.025**2, 0.045**2])
        res = np.array([z_rad - self.p[2], vz_rad - self.v[2]])
        self._inject_and_update(H, R_meas, res)

    def shadow_errors(self, p_true: np.ndarray, v_true: np.ndarray, q_true: np.ndarray) -> tuple[float, float, float]:
        pos_err_cm = float(np.linalg.norm(self.p - p_true)) * 100.0
        vel_err_cms = float(np.linalg.norm(self.v - v_true)) * 100.0
        q_err = quat_mul(quat_conj(q_true), self.q)
        att_err_deg = math.degrees(2.0 * math.acos(float(np.clip(abs(q_err[0]), 0.0, 1.0))))
        return pos_err_cm, vel_err_cms, att_err_deg


# ============================================================================
# Inner Loop: 500 Hz Quaternion LQR Attitude Controller
# ============================================================================
def build_lqr_gain(I_xy: float = I_XY_BASE, I_z: float = 0.50) -> np.ndarray:
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    B = np.zeros((6, 3))
    B[3:, :] = np.diag([1.0 / I_xy, 1.0 / I_xy, 1.0 / I_z])
    Q = np.diag([480.0, 480.0, 35.0, 160.0, 160.0, 14.0])
    R = np.diag([0.025, 0.025, 0.25])
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.inv(R) @ B.T @ P


# ============================================================================
# Outer Loop: 20 Hz Warm-Started Lossless Convexification (LCVx) Solver
# ============================================================================
class LCVxHoverSolver:
    def __init__(self, horizon_nodes: int = 12, dt: float = 0.12):
        self.N = horizon_nodes
        self.dt = dt
        self.last_slack_gap_n: float = 0.0
        self.prev_z: np.ndarray | None = None
        self._last_abort_mode = "NONE"

        N = self.N
        self.Gamma_p = np.zeros((3 * N, 3 * N))
        self.Gamma_v = np.zeros((3 * N, 3 * N))
        for k in range(N):
            for j in range(k + 1):
                dt_kj = (k - j) * dt
                self.Gamma_v[3 * k : 3 * k + 3, 3 * j : 3 * j + 3] = dt * np.eye(3)
                self.Gamma_p[3 * k : 3 * k + 3, 3 * j : 3 * j + 3] = (
                    dt * dt_kj + 0.5 * dt**2
                ) * np.eye(3)

        self.D = np.zeros((3 * (N - 1), 3 * N))
        for k in range(N - 1):
            self.D[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = -np.eye(3)
            self.D[3 * k : 3 * k + 3, 3 * k + 3 : 3 * k + 6] = np.eye(3)

    def reset(self) -> None:
        self.last_slack_gap_n = 0.0
        self.prev_z = None
        self._last_abort_mode = "NONE"

    def solve(
        self,
        pos_com: np.ndarray,
        vel_com: np.ndarray,
        pin_pos: np.ndarray,
        mass: float,
        t_min: float = THRUST_MIN,
        t_max: float = THRUST_MAX,
        abort_mode: str = "NONE",
    ) -> np.ndarray:
        if abort_mode != self._last_abort_mode:
            self.prev_z = None
            self._last_abort_mode = abort_mode

        p0 = pos_com.copy()
        v0 = vel_com.copy()
        pin_z = float(pin_pos[2])

        if abort_mode == "DIVERT":
            xy_goal = DIVERT_PAD_XY.copy()
            lat_err = float(np.linalg.norm(p0[:2] - xy_goal))
            v_xy_mag = float(np.linalg.norm(v0[:2]))
            clear_of_tower = (p0[0] >= 4.5) or (lat_err <= 2.2)
            z_goal = 0.65 if clear_of_tower else max(8.5 - PIN_OFFSET_Z, p0[2] - 1.2)
            p_goal = np.array([xy_goal[0], xy_goal[1], z_goal])
            alt_above_slot = max(pin_z - 1.1, 0.0)
            max_tilt = math.radians(22.0 if not clear_of_tower else (12.0 if alt_above_slot > 3.0 else 3.5))
        else:
            approach_bias_x = 0.30 * float(np.clip((pin_z - 5.5) / 3.5, 0.0, 1.0))
            xy_goal = np.array([approach_bias_x, 0.0])
            lat_err = float(np.linalg.norm(p0[:2] - xy_goal))
            v_xy_mag = float(np.linalg.norm(v0[:2]))
            com_hover_z = float(HOVER_TARGET[2]) - PIN_OFFSET_Z + 0.075
            z_standoff_pin = GATE_PIN_Z + min(3.5, 2.2 * max(0.0, lat_err - 0.25))
            z_gate_com = z_standoff_pin - PIN_OFFSET_Z + 0.075
            funnel_alpha = float(np.clip(1.0 - (lat_err - 0.14) / 0.35, 0.0, 1.0))
            z_goal = (1.0 - funnel_alpha) * z_gate_com + funnel_alpha * com_hover_z
            p_goal = np.array([xy_goal[0], xy_goal[1], z_goal])
            alt_above_slot = max(pin_z - HOVER_TARGET[2], 0.0)
            if alt_above_slot > 3.5:
                max_tilt = math.radians(15.0)
            elif alt_above_slot > 1.3:
                max_tilt = math.radians(10.0)
            else:
                taper_alt = float(np.clip(alt_above_slot / 1.3, 0.0, 1.0))
                taper_err = float(np.clip(max(lat_err / 0.25, v_xy_mag / 0.35), 0.0, 1.0))
                max_tilt = math.radians(1.6 + 6.4 * max(0.5 * taper_alt, taper_err))
        cos_tilt = math.cos(max_tilt)

        N = self.N
        dt = self.dt
        scale_a = G0
        g_vec = np.array([0.0, 0.0, -G0])

        p_free = np.zeros((N, 3))
        v_free = np.zeros((N, 3))
        p_ref = np.zeros((N, 3))
        v_ref = np.zeros((N, 3))

        p_sim = p0.copy()
        for k in range(N):
            tk = (k + 1) * dt
            p_free[k] = p0 + tk * v0 + 0.5 * (tk**2) * g_vec
            v_free[k] = v0 + tk * g_vec

            e_xy = p_sim[:2] - p_goal[:2]
            dist_xy = float(np.linalg.norm(e_xy))
            if dist_xy > 1e-6:
                spd_xy = min(0.48 * dist_xy, math.sqrt(2.0 * 0.45 * dist_xy), 1.15)
                v_des_xy = -(e_xy / dist_xy) * spd_xy
            else:
                v_des_xy = np.zeros(2)

            ez = p_sim[2] - p_goal[2]
            abs_ez = abs(ez)
            if abs_ez > 1e-6:
                max_vz_lat = 1.6 if (lat_err > 0.35 and alt_above_slot < 4.5) else 6.0
                spd_z = min(1.85 * abs_ez, math.sqrt(2.0 * 6.0 * abs_ez), max_vz_lat)
                v_des_z = -math.copysign(spd_z, ez)
            else:
                v_des_z = 0.0

            v_ref[k] = np.array([v_des_xy[0], v_des_xy[1], v_des_z])
            p_sim = p_sim + v_ref[k] * dt
            p_ref[k] = p_sim.copy()

        W_p_diag = np.tile([8.5, 8.5, 22.0], N)
        W_v_diag = np.tile([34.0, 34.0, 16.0], N)
        W_p_diag[-3:] *= 2.0
        W_v_diag[-3:] *= 2.0

        Gp = self.Gamma_p * scale_a
        Gv = self.Gamma_v * scale_a
        dp_free = (p_free - p_ref).reshape(-1)
        dv_free = (v_free - v_ref).reshape(-1)

        H_u = (
            (Gp.T * W_p_diag) @ Gp
            + (Gv.T * W_v_diag) @ Gv
            + 1.35 * (self.D.T @ self.D)
        )
        f_u = (Gp.T * W_p_diag) @ dp_free + (Gv.T * W_v_diag) @ dv_free
        c0 = 0.5 * float(np.dot(dp_free, W_p_diag * dp_free) + np.dot(dv_free, W_v_diag * dv_free))

        u_min_n = (t_min / mass) / scale_a
        u_max_n = (t_max / mass) / scale_a
        w_slack = 0.25

        def obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            u = z[: 3 * N]
            s = z[3 * N :]
            Hu = H_u @ u
            val = c0 + 0.5 * float(np.dot(u, Hu)) + float(np.dot(f_u, u)) + w_slack * float(np.sum(s))
            grad = np.empty(4 * N)
            grad[: 3 * N] = Hu + f_u
            grad[3 * N :] = w_slack
            return val, grad

        J_base = np.zeros((2 * N, 4 * N))
        for k in range(N):
            J_base[N + k, 3 * k + 2] = 1.0
            J_base[N + k, 3 * N + k] = -cos_tilt

        def con_ineq(z: np.ndarray) -> np.ndarray:
            u_mat = z[: 3 * N].reshape(N, 3)
            s = z[3 * N :]
            c_soc = s**2 - np.sum(u_mat**2, axis=1)
            c_tilt = u_mat[:, 2] - s * cos_tilt
            return np.concatenate([c_soc, c_tilt])

        def con_ineq_jac(z: np.ndarray) -> np.ndarray:
            J = J_base.copy()
            u_mat = z[: 3 * N].reshape(N, 3)
            s = z[3 * N :]
            for k in range(N):
                J[k, 3 * k : 3 * k + 3] = -2.0 * u_mat[k]
                J[k, 3 * N + k] = 2.0 * s[k]
            return J

        bounds = [
            (-u_max_n, u_max_n),
            (-u_max_n, u_max_n),
            (u_min_n * cos_tilt, u_max_n),
        ] * N + [(u_min_n, u_max_n)] * N

        a_des = ((v_ref[0] - v0) / dt - g_vec) / scale_a
        uz_0 = float(np.clip(a_des[2], u_min_n * cos_tilt + 0.03, u_max_n - 0.08))
        max_xy_0 = uz_0 * math.tan(max_tilt) * 0.85
        uxy_0 = a_des[:2]
        uxy_norm = float(np.linalg.norm(uxy_0))
        if uxy_norm > max_xy_0 and uxy_norm > 1e-6:
            uxy_0 = uxy_0 * (max_xy_0 / uxy_norm)
        u_init = np.array([uxy_0[0], uxy_0[1], uz_0])
        s_init = float(np.clip(np.linalg.norm(u_init), u_min_n, u_max_n))

        if self.prev_z is not None and self.prev_z.shape == (4 * N,):
            u_prev = self.prev_z[: 3 * N].reshape(N, 3)
            s_prev = self.prev_z[3 * N :]
            z0 = np.concatenate([
                np.vstack([u_prev[1:], u_prev[-1:]]).reshape(-1),
                np.clip(np.concatenate([s_prev[1:], s_prev[-1:]]), u_min_n, u_max_n),
            ])
        else:
            z0 = np.zeros(4 * N)
            for k in range(N):
                z0[3 * k : 3 * k + 3] = u_init
                z0[3 * N + k] = s_init

        res = minimize(
            obj_and_grad,
            z0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints={"type": "ineq", "fun": con_ineq, "jac": con_ineq_jac},
            options={"maxiter": 120, "ftol": 1e-8, "disp": False},
        )
        z_opt = res.x if np.all(np.isfinite(res.x)) else z0
        self.prev_z = z_opt.copy()

        u_opt_mat = z_opt[: 3 * N].reshape(N, 3)
        s_opt = z_opt[3 * N :]
        u_norms = np.linalg.norm(u_opt_mat, axis=1)
        self.last_slack_gap_n = float(np.max(np.abs(s_opt - u_norms))) * mass * scale_a

        f_vec = (mass * scale_a) * z_opt[0:3]
        f_z = max(float(f_vec[2]), t_min * cos_tilt)
        f_xy_norm = float(np.linalg.norm(f_vec[:2]))
        max_xy = f_z * math.tan(max_tilt)
        if f_xy_norm > max_xy and f_xy_norm > 1e-6:
            f_vec[:2] *= max_xy / f_xy_norm
        f_vec[2] = f_z
        mag = float(np.linalg.norm(f_vec))
        clamped_mag = float(np.clip(mag, t_min, t_max))
        return f_vec * (clamped_mag / max(mag, 1e-6))


# ============================================================================
# Dual-Pod (Upper + Lower Skirt) 16-Valve RCS Allocator
# ============================================================================
_DUAL_RCS_CACHE = {"init": False}




_CAD8_RCS_CACHE = {"init": False, "ids": {}}


def _apply_cad8_rcs(model, data, phase: str, q_nav, q_des, omega_nav) -> bool:
    if not _CAD8_RCS_CACHE["init"]:
        names = [
            "rcs_nose_px_act", "rcs_nose_nx_act",
            "rcs_nose_py_act", "rcs_nose_ny_act",
            "rcs_aft_roll_px_py_act", "rcs_aft_roll_px_ny_act",
            "rcs_aft_roll_nx_py_act", "rcs_aft_roll_nx_ny_act",
        ]
        _CAD8_RCS_CACHE["ids"] = {
            n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names
        }
        _CAD8_RCS_CACHE["init"] = True

    ids = _CAD8_RCS_CACHE["ids"]
    if ids.get("rcs_nose_px_act", -1) < 0:
        return False

    for aid in ids.values():
        if aid >= 0:
            data.ctrl[aid] = 0.0

    if phase == "CAUGHT":
        return True

    q_err = quat_mul(quat_conj(q_nav), q_des)
    sign_w = 1.0 if q_err[0] >= 0.0 else -1.0
    e_att = -2.0 * sign_w * q_err[1:4]
    u_cmd = np.clip(14.0 * e_att - 6.5 * omega_nav, -6.0, 6.0)

    # Pitch (tau_y): nose_nx pitches +Y, nose_px pitches -Y
    if u_cmd[1] > 0.05:
        data.ctrl[ids["rcs_nose_nx_act"]] = float(u_cmd[1])
    elif u_cmd[1] < -0.05:
        data.ctrl[ids["rcs_nose_px_act"]] = float(-u_cmd[1])

    # Roll/Lateral attitude (tau_x): nose_py generates +X torque, nose_ny generates -X torque
    if u_cmd[0] > 0.05:
        data.ctrl[ids["rcs_nose_py_act"]] = float(u_cmd[0])
    elif u_cmd[0] < -0.05:
        data.ctrl[ids["rcs_nose_ny_act"]] = float(-u_cmd[0])

    # Z-axis roll (tau_z): coupled aft roll pairs
    if u_cmd[2] > 0.05:
        val = float(min(6.0, 0.5 * u_cmd[2]))
        data.ctrl[ids["rcs_aft_roll_px_py_act"]] = val
        data.ctrl[ids["rcs_aft_roll_nx_ny_act"]] = val
    elif u_cmd[2] < -0.05:
        val = float(min(6.0, -0.5 * u_cmd[2]))
        data.ctrl[ids["rcs_aft_roll_px_ny_act"]] = val
        data.ctrl[ids["rcs_aft_roll_nx_py_act"]] = val

    return True


def apply_dual_rcs(model: mujoco.MjModel, data: mujoco.MjData, phase: str, q_cur: np.ndarray, q_ref: np.ndarray, w_cur: np.ndarray) -> None:
    if not _DUAL_RCS_CACHE["init"]:
        names = [
            "dual_rcs_fwd_px", "dual_rcs_fwd_nx", "dual_rcs_fwd_py", "dual_rcs_fwd_ny",
            "dual_rcs_fwd_roll_pos_a", "dual_rcs_fwd_roll_pos_b", "dual_rcs_fwd_roll_neg_a", "dual_rcs_fwd_roll_neg_b",
            "dual_rcs_aft_px", "dual_rcs_aft_nx", "dual_rcs_aft_py", "dual_rcs_aft_ny",
            "dual_rcs_aft_roll_pos_a", "dual_rcs_aft_roll_pos_b", "dual_rcs_aft_roll_neg_a", "dual_rcs_aft_roll_neg_b",
        ]
        act_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_act") for n in names}
        plume_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_plume") for n in names}
        _DUAL_RCS_CACHE.update({
            "init": True,
            "act_ids": act_ids,
            "plume_ids": plume_ids,
            "lever_z": 0.6691,
            "lever_r": 0.2290,
            "f_max": 18.00,
        })
    act_ids = _DUAL_RCS_CACHE["act_ids"]
    if act_ids["dual_rcs_fwd_px"] < 0:
        return

    w0, x0, y0, z0 = q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]
    w1, x1, y1, z1 = q_ref[0], q_ref[1], q_ref[2], q_ref[3]
    qe = np.array([
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ]) * 2.0
    if (w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1) < 0.0:
        qe = -qe

    if phase == "FLIP":
        kp_xy, kd_xy, kp_z, kd_z, deadband = 24.0, 7.5, 14.0, 4.5, 0.01
    elif phase == "FLOP":
        kp_xy, kd_xy, kp_z, kd_z, deadband = 10.0, 4.0, 12.0, 4.0, 0.03
    else:
        kp_xy, kd_xy, kp_z, kd_z, deadband = 12.0, 4.5, 16.0, 5.0, 0.018

    tau_x = kp_xy * float(qe[0]) - kd_xy * float(w_cur[0])
    tau_y = kp_xy * float(qe[1]) - kd_xy * float(w_cur[1])
    tau_z = kp_z * float(qe[2]) - kd_z * float(w_cur[2])

    f_couple_x = tau_x / max(2.0 * _DUAL_RCS_CACHE["lever_z"], 0.2)
    f_couple_y = tau_y / max(2.0 * _DUAL_RCS_CACHE["lever_z"], 0.2)
    f_roll = tau_z / max(2.0 * _DUAL_RCS_CACHE["lever_r"], 0.1)

    f_max = _DUAL_RCS_CACHE["f_max"]
    u_x = float(np.clip(abs(f_couple_x) / f_max, 0.0, 1.0)) if abs(qe[0]) > deadband or abs(w_cur[0]) > 0.08 else 0.0
    u_y = float(np.clip(abs(f_couple_y) / f_max, 0.0, 1.0)) if abs(qe[1]) > deadband or abs(w_cur[1]) > 0.08 else 0.0
    u_r = float(np.clip(abs(f_roll) / f_max, 0.0, 1.0)) if abs(qe[2]) > 0.012 or abs(w_cur[2]) > 0.06 else 0.0

    cmds = {n: 0.0 for n in act_ids}
    if f_couple_x >= 0.0:
        cmds["dual_rcs_fwd_py"] = cmds["dual_rcs_aft_ny"] = u_x
    else:
        cmds["dual_rcs_fwd_ny"] = cmds["dual_rcs_aft_py"] = u_x

    if f_couple_y >= 0.0:
        cmds["dual_rcs_fwd_nx"] = cmds["dual_rcs_aft_px"] = u_y
    else:
        cmds["dual_rcs_fwd_px"] = cmds["dual_rcs_aft_nx"] = u_y

    if f_roll >= 0.0:
        cmds["dual_rcs_fwd_roll_pos_a"] = cmds["dual_rcs_fwd_roll_pos_b"] = 0.5 * u_r
        cmds["dual_rcs_aft_roll_pos_a"] = cmds["dual_rcs_aft_roll_pos_b"] = 0.5 * u_r
    else:
        cmds["dual_rcs_fwd_roll_neg_a"] = cmds["dual_rcs_fwd_roll_neg_b"] = 0.5 * u_r
        cmds["dual_rcs_aft_roll_neg_a"] = cmds["dual_rcs_aft_roll_neg_b"] = 0.5 * u_r

    plume_ids = _DUAL_RCS_CACHE["plume_ids"]
    for n, val in cmds.items():
        data.ctrl[act_ids[n]] = val
        gid = plume_ids[n]
        if gid >= 0:
            model.geom_rgba[gid, 3] = 0.85 * val if val > 0.03 else 0.0
