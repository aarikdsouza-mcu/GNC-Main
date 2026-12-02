import numpy as np
from scipy.spatial.transform import Rotation


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=float)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    # q is [w, x, y, z] -> scipy expects [x, y, z, w]
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def _rot_to_quat(R: np.ndarray) -> np.ndarray:
    xyzw = Rotation.from_matrix(R).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)
    return q / np.linalg.norm(q)


def _wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class SevenSensorSuiteSim:
    """Simulates realistic noisy multi-rate measurements for the 7 GNC sensors."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        # Turn-on biases for Primary (ICM-42688-P) and Backup (BMI088) IMUs
        self.ba1 = np.array([0.035, -0.028, 0.042])
        self.bg1 = np.deg2rad(np.array([0.18, -0.15, 0.22]))
        self.ba2 = np.array([-0.040, 0.031, -0.036])
        self.bg2 = np.deg2rad(np.array([-0.20, 0.19, -0.16]))
        self.baro_offset = 0.18

    def sample_dual_imu(
        self,
        f_B_true: np.ndarray,
        omega_B_true: np.ndarray,
        dt: float,
        ignition_transient: bool = False,
    ) -> dict:
        # Bias random walk
        self.ba1 += self.rng.normal(0.0, 0.002 * np.sqrt(dt), 3)
        self.bg1 += self.rng.normal(0.0, np.deg2rad(0.01) * np.sqrt(dt), 3)
        self.ba2 += self.rng.normal(0.0, 0.0025 * np.sqrt(dt), 3)
        self.bg2 += self.rng.normal(0.0, np.deg2rad(0.012) * np.sqrt(dt), 3)

        vib_scale = 4.5 if ignition_transient else 1.0
        a1 = f_B_true + self.ba1 + self.rng.normal(0.0, 0.06 * vib_scale, 3)
        w1 = omega_B_true + self.bg1 + self.rng.normal(0.0, np.deg2rad(0.15) * vib_scale, 3)

        # Occasional single-axis vibration spike on IMU1 during relight transient
        if ignition_transient and self.rng.random() < 0.15:
            a1[2] += self.rng.choice([-1.0, 1.0]) * 6.5

        a2 = f_B_true + self.ba2 + self.rng.normal(0.0, 0.08 * (1.5 if ignition_transient else 1.0), 3)
        w2 = omega_B_true + self.bg2 + self.rng.normal(0.0, np.deg2rad(0.20), 3)

        return {"a1": a1, "w1": w1, "a2": a2, "w2": w2}

    def sample_baro(self, z_true: float) -> float:
        self.baro_offset += self.rng.normal(0.0, 0.004)
        return float(z_true + self.baro_offset + self.rng.normal(0.0, 0.32))

    def sample_gnss_mag(self, pos_true: np.ndarray, vel_true: np.ndarray, yaw_true: float) -> dict | None:
        if pos_true[2] < 4.5:
            return None
        # Steel tower structure induces multipath below 14 m
        multipath = 3.5 if pos_true[2] < 14.0 else 1.0
        sigma_xy = 0.035 * multipath
        sigma_z = 0.075 * multipath
        sigma_v = 0.045 * multipath
        sigma_yaw = np.deg2rad(1.1 * multipath)

        pos_m = pos_true + np.array([
            self.rng.normal(0.0, sigma_xy),
            self.rng.normal(0.0, sigma_xy),
            self.rng.normal(0.0, sigma_z),
        ])
        vel_m = vel_true + self.rng.normal(0.0, sigma_v, 3)
        yaw_m = _wrap_pi(yaw_true + self.rng.normal(0.0, sigma_yaw))
        return {
            "pos": pos_m,
            "vel": vel_m,
            "yaw": yaw_m,
            "sigma_xy": sigma_xy,
            "sigma_z": sigma_z,
            "sigma_v": sigma_v,
            "sigma_yaw": sigma_yaw,
        }

    def sample_lidar(self, pos_true: np.ndarray, vel_true: np.ndarray, R_IB_true: np.ndarray) -> dict | None:
        cos_tilt = float(R_IB_true[2, 2])
        if pos_true[2] > 145.0 or cos_tilt < 0.65:
            return None
        slant_true = pos_true[2] / cos_tilt
        sigma_range = 0.018 + 0.0018 * slant_true
        sigma_vz = 0.035
        return {
            "range": float(slant_true + self.rng.normal(0.0, sigma_range)),
            "vz": float(vel_true[2] + self.rng.normal(0.0, sigma_vz)),
            "sigma_range": sigma_range,
            "sigma_vz": sigma_vz,
        }

    def sample_optical_flow(self, pos_true: np.ndarray, vel_true: np.ndarray) -> dict | None:
        if pos_true[2] > 52.0 or pos_true[2] < 0.5:
            return None
        sigma_vxy = 0.025 + 0.0005 * pos_true[2]
        return {
            "vxy": vel_true[:2] + self.rng.normal(0.0, sigma_vxy, 2),
            "sigma_vxy": sigma_vxy,
        }

    def sample_tower_vision(self, pos_true: np.ndarray, yaw_true: float) -> dict | None:
        lat_dist = float(np.hypot(pos_true[0], pos_true[1]))
        if pos_true[2] > 18.5 or lat_dist > 3.5:
            return None
        sigma_xyz = 0.006  # 6 mm stereo/AprilTag accuracy
        sigma_yaw = np.deg2rad(0.30)
        return {
            "pos": pos_true + self.rng.normal(0.0, sigma_xyz, 3),
            "yaw": _wrap_pi(yaw_true + self.rng.normal(0.0, sigma_yaw)),
            "sigma_xyz": sigma_xyz,
            "sigma_yaw": sigma_yaw,
        }


class ErrorStateKalmanFilter:
    """15-state ESKF fusing Dual-IMU, Baro, RTK-GNSS/Mag, LiDAR, Optical Flow, and Tower Vision."""

    def __init__(self, pos0: np.ndarray, vel0: np.ndarray, R_IB0: np.ndarray, g0: float = 9.80665):
        self.g_I = np.array([0.0, 0.0, -g0], dtype=float)
        self.p = pos0.astype(float).copy()
        self.v = vel0.astype(float).copy()
        self.q = _rot_to_quat(R_IB0)
        self.ba = np.zeros(3, dtype=float)
        self.bg = np.zeros(3, dtype=float)
        self.omega_est = np.zeros(3, dtype=float)

        self.P = np.diag([
            0.05**2, 0.05**2, 0.08**2,          # dp
            0.05**2, 0.05**2, 0.05**2,          # dv
            np.deg2rad(0.5)**2, np.deg2rad(0.5)**2, np.deg2rad(1.0)**2,  # dtheta
            0.05**2, 0.05**2, 0.05**2,          # dba
            np.deg2rad(0.3)**2, np.deg2rad(0.3)**2, np.deg2rad(0.3)**2,  # dbg
        ])

    def fuse_dual_imu(self, imu: dict) -> tuple[np.ndarray, np.ndarray]:
        """Sensor 1 & 2: Consistency-checked inverse-variance fusion of Primary & Backup IMUs."""
        a1, w1 = imu["a1"], imu["w1"]
        a2, w2 = imu["a2"], imu["w2"]

        if np.linalg.norm(a1 - a2) > 2.5:
            # Reject transient spike on whichever unit deviates further from predicted specific force
            f_pred = _quat_to_rot(self.q).T @ (-self.g_I) + self.ba
            if np.linalg.norm(a1 - f_pred) > np.linalg.norm(a2 - f_pred):
                a_fused = a2
            else:
                a_fused = a1
        else:
            a_fused = 0.62 * a1 + 0.38 * a2

        w_fused = 0.62 * w1 + 0.38 * w2
        return a_fused, w_fused

    def predict(self, imu: dict, dt: float) -> None:
        a_m, w_m = self.fuse_dual_imu(imu)
        a_b = a_m - self.ba
        w_b = w_m - self.bg
        self.omega_est = w_b.copy()

        R = _quat_to_rot(self.q)
        a_I = R @ a_b + self.g_I

        # Nominal state integration (midpoint attitude)
        dtheta = w_b * dt
        dq = np.array([1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]])
        dq /= np.linalg.norm(dq)
        q_next = _quat_mul(self.q, dq)
        q_next /= np.linalg.norm(q_next)
        R_next = _quat_to_rot(q_next)
        a_I_mid = 0.5 * (a_I + (R_next @ a_b + self.g_I))

        self.p = self.p + self.v * dt + 0.5 * a_I_mid * (dt**2)
        self.v = self.v + a_I_mid * dt
        self.q = q_next

        # Error-state transition matrix Phi (2nd order)
        F = np.zeros((15, 15), dtype=float)
        F[0:3, 3:6] = np.eye(3)
        F[3:6, 6:9] = -R @ _skew(a_b)
        F[3:6, 9:12] = -R
        F[6:9, 6:9] = -_skew(w_b)
        F[6:9, 12:15] = -np.eye(3)

        Fdt = F * dt
        Phi = np.eye(15) + Fdt + 0.5 * (Fdt @ Fdt)

        Qc = np.diag([
            0.0, 0.0, 0.0,
            0.12**2, 0.12**2, 0.12**2,
            np.deg2rad(0.25)**2, np.deg2rad(0.25)**2, np.deg2rad(0.25)**2,
            0.005**2, 0.005**2, 0.005**2,
            np.deg2rad(0.02)**2, np.deg2rad(0.02)**2, np.deg2rad(0.02)**2,
        ])
        self.P = Phi @ self.P @ Phi.T + Qc * dt

    def _apply_update(self, z_err: np.ndarray, H: np.ndarray, R_cov: np.ndarray, chi2_gate: float) -> bool:
        S = H @ self.P @ H.T + R_cov
        nis = float(z_err.T @ np.linalg.solve(S, z_err))
        if nis > chi2_gate:
            return False

        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ z_err

        self.p += dx[0:3]
        self.v += dx[3:6]
        dth = dx[6:9]
        dq = np.array([1.0, 0.5 * dth[0], 0.5 * dth[1], 0.5 * dth[2]])
        dq /= np.linalg.norm(dq)
        self.q = _quat_mul(self.q, dq)
        self.q /= np.linalg.norm(self.q)
        self.ba += dx[9:12]
        self.bg += dx[12:15]

        IKH = np.eye(15) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R_cov @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def update_baro(self, z_baro: float) -> bool:
        """Sensor 3: High-precision barometric altitude."""
        H = np.zeros((1, 15), dtype=float)
        H[0, 2] = 1.0
        z_err = np.array([z_baro - self.p[2]])
        return self._apply_update(z_err, H, np.array([[0.35**2]]), chi2_gate=12.0)

    def update_gnss_mag(self, meas: dict) -> None:
        """Sensor 4: RTK-GNSS position/velocity + Magnetometer heading."""
        H_pv = np.zeros((6, 15), dtype=float)
        H_pv[0:3, 0:3] = np.eye(3)
        H_pv[3:6, 3:6] = np.eye(3)
        z_err = np.concatenate([meas["pos"] - self.p, meas["vel"] - self.v])
        R_pv = np.diag([
            meas["sigma_xy"]**2, meas["sigma_xy"]**2, meas["sigma_z"]**2,
            meas["sigma_v"]**2, meas["sigma_v"]**2, meas["sigma_v"]**2,
        ])
        self._apply_update(z_err, H_pv, R_pv, chi2_gate=18.5)
        self._update_yaw(meas["yaw"], meas["sigma_yaw"])

    def update_lidar(self, meas: dict) -> bool:
        """Sensor 5: Downward mmWave Radar / LiDAR slant range + vertical velocity."""
        R = _quat_to_rot(self.q)
        cos_tilt = max(float(R[2, 2]), 0.4)
        range_pred = self.p[2] / cos_tilt

        H = np.zeros((2, 15), dtype=float)
        H[0, 2] = 1.0 / cos_tilt
        # Attitude coupling: d(p_z / R_22)/dtheta = (p_z / R_22^2) * (R @ [e3]_x)[2, :]
        dR22_dth = -(R @ _skew(np.array([0.0, 0.0, 1.0])))[2, :]
        H[0, 6:9] = -(self.p[2] / (cos_tilt**2)) * dR22_dth
        H[1, 5] = 1.0

        z_err = np.array([meas["range"] - range_pred, meas["vz"] - self.v[2]])
        R_cov = np.diag([meas["sigma_range"]**2, meas["sigma_vz"]**2])
        return self._apply_update(z_err, H, R_cov, chi2_gate=14.0)

    def update_optical_flow(self, meas: dict) -> bool:
        """Sensor 6: Ground-referenced optical flow horizontal velocity."""
        H = np.zeros((2, 15), dtype=float)
        H[0, 3] = 1.0
        H[1, 4] = 1.0
        z_err = meas["vxy"] - self.v[:2]
        R_cov = np.eye(2) * (meas["sigma_vxy"]**2)
        return self._apply_update(z_err, H, R_cov, chi2_gate=14.0)

    def update_tower_vision(self, meas: dict) -> None:
        """Sensor 7: Tower-mounted stereo / AprilTag fiducial relative pose."""
        H = np.zeros((3, 15), dtype=float)
        H[0:3, 0:3] = np.eye(3)
        z_err = meas["pos"] - self.p
        R_cov = np.eye(3) * (meas["sigma_xyz"]**2)
        self._apply_update(z_err, H, R_cov, chi2_gate=16.0)
        self._update_yaw(meas["yaw"], meas["sigma_yaw"])

    def _update_yaw(self, yaw_meas: float, sigma_yaw: float) -> bool:
        R = _quat_to_rot(self.q)
        x_B = R[:, 0]
        denom = x_B[0]**2 + x_B[1]**2
        if denom < 1e-4:
            return False
        yaw_pred = float(np.arctan2(x_B[1], x_B[0]))
        r_yaw = _wrap_pi(yaw_meas - yaw_pred)

        dpsi_dxB = np.array([-x_B[1] / denom, x_B[0] / denom, 0.0])
        dxB_dth = -R @ _skew(np.array([1.0, 0.0, 0.0]))
        H = np.zeros((1, 15), dtype=float)
        H[0, 6:9] = dpsi_dxB @ dxB_dth
        return self._apply_update(np.array([r_yaw]), H, np.array([[sigma_yaw**2]]), chi2_gate=12.0)

    def get_nav_state(self, true_state: dict) -> dict:
        R_est = _quat_to_rot(self.q)
        collar_est = self.p + R_est @ np.array([0.0, 0.0, 0.66])
        speed_est = float(np.linalg.norm(self.v))
        return {
            "time": true_state["time"],
            "pos": self.p.copy(),
            "vel": self.v.copy(),
            "R_IB": R_est,
            "omega_B": self.omega_est.copy(),
            "collar_pos": collar_est,
            "mass_kg": true_state["mass_kg"],
            "q_dyn": 0.5 * 1.225 * speed_est * speed_est,
        }
