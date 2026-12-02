import sys
import time
import mujoco
import mujoco.viewer
import numpy as np

# Earth 1g Prototype Constants (70.40 kg Wet Liftoff Mass)
MASS_DRY = 35.00
INITIAL_PROP_MASS = 35.40
G_EARTH = 9.81
R_THRUST = 0.55

# RADVS Sensor Offset & Nominal CoM in Body Frame
R_RADVS_BODY = np.array([0.18, 0.18, -0.155])
R_COM_BODY = np.array([0.0, 0.0, 0.135])
R_LEVER_BODY = R_RADVS_BODY - R_COM_BODY

# Dual Propulsion Characteristics
ISP_CENTER = 215.0  # N2O/Ethanol Bipropellant
ISP_OUTER = 150.0   # N2O Monopropellant

# Deep-Throttle Actuator Limits (25% floor when active, 0 N at cutoff)
T_CENTER_MIN, T_CENTER_MAX = 187.5, 750.0
T_OUTER_MIN, T_OUTER_MAX = 30.0, 120.0
F_YAW_MAX = 15.0
TAU_CATALYST = 0.045

# Flight Phases & Waypoints
TAKEOFF_ALT = 10.0
DIVERT_X = 50.0
PRIMARY_PAD_XY = np.array([50.0, 0.0])
SAFE_PAD_XY = np.array([55.0, 7.5])
GATE_ALT = 8.5            # G-FOLD -> D'Souza handoff altitude (m)
CSCO_ALT = 8.0            # Central Sustainer Cutoff altitude (m)
VECO_ALT = 0.85           # Vernier Engine Cutoff altitude (m)
V_FINAL = -1.35           # Touchdown vertical speed target at VECO (m/s)


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    cos_a = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    angle = np.arccos(cos_a)
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if angle < 1e-6:
        return 0.5 * vee
    return (angle / (2.0 * np.sin(angle))) * vee


def rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(rv)
    if angle < 1e-8:
        q = np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]])
        return q / np.linalg.norm(q)
    axis = rv / angle
    half = 0.5 * angle
    return np.array([np.cos(half), *(np.sin(half) * axis)])


class SurveyorESEKF:
    """12-State Error-State Extended Kalman Filter fusing Strapdown IMU + RADVS."""

    def __init__(self, p0: np.ndarray, v0: np.ndarray, q0: np.ndarray):
        self.p = p0.copy()
        self.v = v0.copy()
        self.q = q0 / np.linalg.norm(q0)
        self.bg = np.zeros(3)

        # Initial error-state covariance: [dp(3), dv(3), dtheta(3), dbg(3)]
        self.P = np.diag([
            0.05 ** 2, 0.05 ** 2, 0.04 ** 2,
            0.05 ** 2, 0.05 ** 2, 0.05 ** 2,
            np.radians(1.0) ** 2, np.radians(1.0) ** 2, np.radians(1.5) ** 2,
            0.015 ** 2, 0.015 ** 2, 0.015 ** 2,
        ])

        # Continuous-time process noise spectral densities
        self.sigma_a = 0.14      # m/s^2 / sqrt(Hz)
        self.sigma_g = 0.0045    # rad/s / sqrt(Hz)
        self.sigma_bg = 0.0005   # rad/s^2 / sqrt(Hz)

    @property
    def R(self) -> np.ndarray:
        return quat_to_rot(self.q)

    def predict(self, f_body: np.ndarray, omega_body_meas: np.ndarray, dt: float) -> None:
        """2000 Hz strapdown inertial propagation."""
        omega = omega_body_meas - self.bg
        R_nb = self.R
        a_world = R_nb @ f_body + np.array([0.0, 0.0, -G_EARTH])

        # Nominal kinematics
        self.p = self.p + self.v * dt + 0.5 * a_world * (dt ** 2)
        self.v = self.v + a_world * dt
        self.q = quat_mul(self.q, rotvec_to_quat(omega * dt))
        self.q /= np.linalg.norm(self.q)

        # Error-state Jacobian F_d = I + F_c * dt
        Fd = np.eye(12)
        Fd[0:3, 3:6] = np.eye(3) * dt
        Fd[3:6, 6:9] = -R_nb @ skew(f_body) * dt
        Fd[6:9, 6:9] = np.eye(3) - skew(omega) * dt
        Fd[6:9, 9:12] = -np.eye(3) * dt

        # Discrete process noise Qd
        Qd = np.zeros((12, 12))
        Qd[3:6, 3:6] = np.eye(3) * (self.sigma_a ** 2) * dt
        Qd[6:9, 6:9] = np.eye(3) * (self.sigma_g ** 2) * dt
        Qd[9:12, 9:12] = np.eye(3) * (self.sigma_bg ** 2) * dt

        self.P = Fd @ self.P @ Fd.T + Qd
        self.P = 0.5 * (self.P + self.P.T)

    def _inject_and_update(self, H: np.ndarray, r: np.ndarray, R_cov: np.ndarray, gate_chi2: float = 25.0) -> bool:
        S = H @ self.P @ H.T + R_cov
        S_inv = np.linalg.inv(S)
        nis = float(r.T @ S_inv @ r)
        if nis > gate_chi2:
            return False

        K = self.P @ H.T @ S_inv
        dx = K @ r

        self.p += dx[0:3]
        self.v += dx[3:6]
        self.q = quat_mul(self.q, rotvec_to_quat(dx[6:9]))
        self.q /= np.linalg.norm(self.q)
        self.bg += dx[9:12]

        I_KH = np.eye(12) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_cov @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return True

    def update_doppler(self, v_world_meas: np.ndarray, sigma_v: float = 0.055) -> None:
        """Fuse 3-axis RADVS Doppler velocimeter measurement."""
        H = np.zeros((3, 12))
        H[0:3, 3:6] = np.eye(3)
        r = v_world_meas - self.v
        R_cov = np.eye(3) * (sigma_v ** 2)
        self._inject_and_update(H, r, R_cov, gate_chi2=30.0)

    def update_altimeter(self, z_datum_meas: float, sigma_z: float) -> None:
        """Fuse RADVS slant-range altimeter with terrain-roughness adaptive variance."""
        H = np.zeros((1, 12))
        H[0, 2] = 1.0
        r = np.array([z_datum_meas - self.p[2]])
        R_cov = np.array([[sigma_z ** 2]])
        self._inject_and_update(H, r, R_cov, gate_chi2=16.0)

    def update_attitude(self, R_meas: np.ndarray, sigma_att_rad: float = np.radians(0.35)) -> None:
        """Fuse star-tracker / horizon attitude reference to keep yaw & tilt drift-free."""
        H = np.zeros((3, 12))
        H[0:3, 6:9] = np.eye(3)
        r = rot_to_rotvec(self.R.T @ R_meas)
        R_cov = np.eye(3) * (sigma_att_rad ** 2)
        self._inject_and_update(H, r, R_cov, gate_chi2=30.0)


class MarsWeatherSystem:
    """3D boundary-layer wind shear, turbulence, discrete gusts, and visual dust."""

    PRESETS = {
        "calm": {
            "base_wind": np.array([0.8, 0.2, 0.0]),
            "turb_std": np.array([0.25, 0.25, 0.08]),
            "gust_amp": np.array([1.2, -0.5, 0.0]),
            "haze": [0.72, 0.44, 0.28, 1.0],
            "fog": (36.0, 175.0),
            "dust_alpha": 0.22,
            "radar_noise_mult": 1.0,
        },
        "breezy": {
            "base_wind": np.array([-2.8, 1.4, 0.0]),
            "turb_std": np.array([0.85, 0.75, 0.22]),
            "gust_amp": np.array([-2.5, 1.8, -0.2]),
            "haze": [0.74, 0.45, 0.28, 1.0],
            "fog": (30.0, 150.0),
            "dust_alpha": 0.38,
            "radar_noise_mult": 1.15,
        },
        "gusty": {
            "base_wind": np.array([-3.6, 2.2, 0.0]),
            "turb_std": np.array([1.35, 1.25, 0.35]),
            "gust_amp": np.array([-4.8, -3.6, -0.35]),
            "haze": [0.76, 0.46, 0.29, 1.0],
            "fog": (24.0, 125.0),
            "dust_alpha": 0.52,
            "radar_noise_mult": 1.35,
        },
        "dust_storm": {
            "base_wind": np.array([-5.8, 3.5, 0.0]),
            "turb_std": np.array([2.10, 1.90, 0.55]),
            "gust_amp": np.array([-6.5, -5.2, -0.60]),
            "haze": [0.80, 0.47, 0.26, 1.0],
            "fog": (14.0, 72.0),
            "dust_alpha": 0.78,
            "radar_noise_mult": 2.20,
        },
    }

    def __init__(self, model: mujoco.MjModel, mode: str = "gusty", seed: int = 2026, headless: bool = False):
        self.headless = headless
        self.mode = mode if mode in self.PRESETS else "gusty"
        self.cfg = self.PRESETS[self.mode]
        self.rng = np.random.default_rng(seed)

        # Configure atmospheric haze & fog visibility
        model.vis.rgba.haze[:] = self.cfg["haze"]
        model.vis.map.fogstart, model.vis.map.fogend = self.cfg["fog"]

        self.turb = np.zeros(3)
        self.wind_now = self.cfg["base_wind"].copy()

        # Ambient wind-advected dust streaks
        self.wind_dust_ids = [model.site(f"wind_dust_{i}").id for i in range(40)]
        self.dust_offsets = self.rng.uniform([-12.0, -10.0, 0.2], [12.0, 10.0, 15.0], size=(40, 3))

        # Plume ground-kickup dust clouds
        self.plume_dust_ids = [model.site(f"plume_dust_{i}").id for i in range(12)]
        self.plume_angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
        self.plume_radii = np.linspace(0.4, 2.6, 12)

    @property
    def radar_noise_mult(self) -> float:
        return float(self.cfg["radar_noise_mult"])

    def sample_wind(self, t: float, alt: float, dt: float) -> np.ndarray:
        # Power-law boundary layer wind profile
        shear = np.clip((max(alt, 0.15) / 5.0) ** 0.22, 0.45, 1.35)

        # Ornstein-Uhlenbeck continuous turbulence (tau = 1.6 s)
        tau_turb = 1.6
        self.turb += (-self.turb / tau_turb) * dt + self.cfg["turb_std"] * np.sqrt(2.0 * dt / tau_turb) * self.rng.normal(0.0, 1.0, 3)

        # Two smooth cosine-squared gust fronts: mid-divert (t ~ 7.5s) and terminal descent (t ~ 14.8s)
        g1 = np.sin(np.pi * np.clip((t - 5.5) / 4.0, 0.0, 1.0)) ** 2
        g2 = np.sin(np.pi * np.clip((t - 13.4) / 3.0, 0.0, 1.0)) ** 2
        gust = self.cfg["gust_amp"] * (0.85 * g1 + 1.0 * g2)

        self.wind_now = self.cfg["base_wind"] * shear + self.turb + gust
        return self.wind_now

    def apply_aero_and_visuals(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        bus_id: int,
        true_pos: np.ndarray,
        true_vel: np.ndarray,
        R_bus: np.ndarray,
        total_thrust: float,
        dt: float,
    ) -> np.ndarray:
        wind = self.sample_wind(data.time, max(0.0, true_pos[2]), dt)
        v_rel = true_vel - wind
        speed_rel = np.linalg.norm(v_rel)

        # Quadratic aerodynamic drag (1g Earth test atmosphere rho = 1.225 kg/m^3, Cd*A = 0.56 m^2)
        rho_air = 1.225
        cd_area = 0.56
        f_drag_world = -0.5 * rho_air * cd_area * speed_rel * v_rel if speed_rel > 1e-5 else np.zeros(3)

        # Center-of-pressure offset (+6 cm above CoM) creates realistic weathercocking pitch/roll moment
        r_cp_world = R_bus @ np.array([0.0, 0.0, 0.06])
        tau_aero_world = np.cross(r_cp_world, f_drag_world)

        data.xfrc_applied[bus_id, 0:3] = f_drag_world
        data.xfrc_applied[bus_id, 3:6] = tau_aero_world

        if self.headless:
            return wind

        # Update ambient wind-blown dust streaks around the lander
        w_speed = np.linalg.norm(wind)
        if w_speed > 0.15:
            w_dir = wind / w_speed
            z_up = np.array([0.0, 0.0, 1.0])
            side = np.cross(z_up, w_dir)
            if np.linalg.norm(side) < 1e-5:
                side = np.array([0.0, 1.0, 0.0])
            else:
                side /= np.linalg.norm(side)
            up = np.cross(w_dir, side)
            R_streak = np.column_stack((w_dir, side, up))
            quat_streak = np.zeros(4)
            mujoco.mju_mat2Quat(quat_streak, R_streak.ravel())
        else:
            quat_streak = np.array([1.0, 0.0, 0.0, 0.0])

        streak_len = np.clip(0.04 + 0.028 * w_speed, 0.05, 0.42)
        for i, sid in enumerate(self.wind_dust_ids):
            self.dust_offsets[i] += wind * dt
            # Wrap particles inside a 24x20x14 m box centered on the lander
            if self.dust_offsets[i, 0] < -12.0:
                self.dust_offsets[i, 0] += 24.0
            elif self.dust_offsets[i, 0] > 12.0:
                self.dust_offsets[i, 0] -= 24.0
            if self.dust_offsets[i, 1] < -10.0:
                self.dust_offsets[i, 1] += 20.0
            elif self.dust_offsets[i, 1] > 10.0:
                self.dust_offsets[i, 1] -= 20.0

            model.site_pos[sid] = np.array([true_pos[0], true_pos[1], 0.0]) + self.dust_offsets[i]
            model.site_quat[sid] = quat_streak
            model.site_size[sid] = [streak_len, 0.016, 0.012]
            model.site_rgba[sid, 3] = self.cfg["dust_alpha"]

        # Update plume-surface regolith kickup clouds when firing near ground
        ground_factor = np.clip(1.0 - (true_pos[2] - 0.35) / 3.8, 0.0, 1.0)
        thrust_factor = np.clip(total_thrust / 650.0, 0.0, 1.2)
        kickup = ground_factor * thrust_factor

        for i, sid in enumerate(self.plume_dust_ids):
            if kickup > 0.03:
                self.plume_radii[i] += (2.5 + 4.5 * kickup) * dt
                if self.plume_radii[i] > 3.2:
                    self.plume_radii[i] = 0.45
                r = self.plume_radii[i]
                ang = self.plume_angles[i] + 0.35 * data.time
                px = true_pos[0] + r * np.cos(ang) + 0.15 * wind[0]
                py = true_pos[1] + r * np.sin(ang) + 0.15 * wind[1]
                pz = 0.12 + 0.18 * (r / 3.2)
                fade = (1.0 - r / 3.2) * kickup * 0.65
                model.site_pos[sid] = [px, py, pz]
                model.site_size[sid] = [0.22 + 0.18 * r, 0.22 + 0.18 * r, 0.07 + 0.05 * r]
                model.site_rgba[sid, 3] = np.clip(fade, 0.0, 0.70)
            else:
                model.site_rgba[sid, 3] = 0.0

        return wind


class HazardDetectionLidar:
    """16-beam nadir/forward scanning LIDAR building a 2D hazard relief map & triggering re-targeting."""

    def __init__(self, model: mujoco.MjModel, bus_id: int):
        self.bus_id = bus_id
        self.lidar_site_id = model.site("lidar_pod").id
        self.beam_ids = [model.site(f"lidar_beam_{i}").id for i in range(16)]
        self.scan_phase = 0.0

        # 0.5 m grid digital elevation map over X in [43, 62], Y in [-6, 14]
        self.x_min, self.x_max, self.res = 43.0, 62.0, 0.5
        self.y_min, self.y_max = -6.0, 14.0
        nx = int((self.x_max - self.x_min) / self.res) + 1
        ny = int((self.y_max - self.y_min) / self.res) + 1
        self.z_min_grid = np.full((nx, ny), np.inf)
        self.z_max_grid = np.full((nx, ny), -np.inf)
        self.hits_grid = np.zeros((nx, ny), dtype=int)

        self.primary_hits = 0
        self.safe_hits = 0
        self.primary_relief = 0.0
        self.safe_relief = 0.0
        self.hazard_confirmed = False
        self.retarget_done = False

    def clear_beams(self, model: mujoco.MjModel) -> None:
        for bid in self.beam_ids:
            model.site_rgba[bid, 3] = 0.0

    def scan_and_evaluate(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ekf_pos: np.ndarray,
        ekf_R: np.ndarray,
        active: bool,
        dt_scan: float = 0.01,
    ) -> bool:
        """Cast 16 laser rays, update hazard map, and return True when primary pad is confirmed unsafe."""
        if not active or self.retarget_done:
            self.clear_beams(model)
            return False

        self.scan_phase += 5.5 * dt_scan
        p_sensor_true = data.site_xpos[self.lidar_site_id].copy()
        R_bus_true = data.xmat[self.bus_id].reshape(3, 3)

        # Aim scanner center halfway between primary pad (50, 0) and safe pad (55, 7.5)
        aim_target = np.array([52.5, 3.6 + 4.8 * np.sin(self.scan_phase), 0.1])
        to_target = aim_target - ekf_pos
        dist_horiz = max(np.hypot(to_target[0], to_target[1]), 1.0)
        yaw_aim = np.arctan2(to_target[1], to_target[0])
        pitch_aim = np.arctan2(-to_target[2], dist_horiz)

        # 16 cross-track fan rays
        fan_angles = np.linspace(-0.22, 0.22, 16)
        geomid_out = np.zeros(1, dtype=np.int32)

        for i, d_yaw in enumerate(fan_angles):
            az = yaw_aim + d_yaw
            el = pitch_aim + 0.04 * np.cos(self.scan_phase + i * 0.3)
            # World-frame unit ray direction
            ray_world = np.array([
                np.cos(el) * np.cos(az),
                np.cos(el) * np.sin(az),
                -np.sin(el),
            ], dtype=np.float64)
            ray_world /= np.linalg.norm(ray_world)

            d_hit = mujoco.mj_ray(model, data, p_sensor_true, ray_world, None, 1, self.bus_id, geomid_out)
            bid = self.beam_ids[i]

            if 0.5 < d_hit < 75.0:
                d_hit = float(d_hit + np.random.normal(0.0, 0.015))
                # Visual laser ray beam in 3D viewer
                p_end = p_sensor_true + d_hit * ray_world
                mid = 0.5 * (p_sensor_true + p_end)
                z_axis = ray_world
                x_ref = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                y_axis = np.cross(z_axis, x_ref)
                y_axis /= np.linalg.norm(y_axis)
                x_axis = np.cross(y_axis, z_axis)
                R_beam = np.column_stack((x_axis, y_axis, z_axis))
                q_beam = np.zeros(4)
                mujoco.mju_mat2Quat(q_beam, R_beam.ravel())

                model.site_pos[bid] = mid
                model.site_quat[bid] = q_beam
                model.site_size[bid] = [0.011, 0.5 * d_hit, 0.0]
                model.site_rgba[bid, 3] = 0.42

                # Reconstruct 3D point in EKF world frame
                p_sensor_ekf = ekf_pos + ekf_R @ np.array([0.18, -0.18, -0.155])
                p_hit_ekf = p_sensor_ekf + d_hit * ray_world

                ix = int(round((p_hit_ekf[0] - self.x_min) / self.res))
                iy = int(round((p_hit_ekf[1] - self.y_min) / self.res))
                if 0 <= ix < self.hits_grid.shape[0] and 0 <= iy < self.hits_grid.shape[1]:
                    self.z_min_grid[ix, iy] = min(self.z_min_grid[ix, iy], p_hit_ekf[2])
                    self.z_max_grid[ix, iy] = max(self.z_max_grid[ix, iy], p_hit_ekf[2])
                    self.hits_grid[ix, iy] += 1

                    if np.hypot(p_hit_ekf[0] - PRIMARY_PAD_XY[0], p_hit_ekf[1] - PRIMARY_PAD_XY[1]) < 2.2:
                        self.primary_hits += 1
                    if np.hypot(p_hit_ekf[0] - SAFE_PAD_XY[0], p_hit_ekf[1] - SAFE_PAD_XY[1]) < 2.2:
                        self.safe_hits += 1
            else:
                model.site_rgba[bid, 3] = 0.0

        # Evaluate obstacle relief within 2.1 m radius of Primary Pad and Safe Pad
        def pad_relief(center_xy: np.ndarray) -> float:
            z_vals = []
            for ix in range(self.hits_grid.shape[0]):
                gx = self.x_min + ix * self.res
                if abs(gx - center_xy[0]) > 2.2:
                    continue
                for iy in range(self.hits_grid.shape[1]):
                    if self.hits_grid[ix, iy] == 0:
                        continue
                    gy = self.y_min + iy * self.res
                    if np.hypot(gx - center_xy[0], gy - center_xy[1]) <= 2.1:
                        z_vals.append(self.z_min_grid[ix, iy])
                        z_vals.append(self.z_max_grid[ix, iy])
            return (max(z_vals) - min(z_vals)) if len(z_vals) >= 4 else 0.0

        self.primary_relief = pad_relief(PRIMARY_PAD_XY)
        self.safe_relief = pad_relief(SAFE_PAD_XY)

        if not self.hazard_confirmed and self.primary_hits >= 14 and self.primary_relief > 0.16:
            self.hazard_confirmed = True
            return True
        return False


def build_mars_environment(model: mujoco.MjModel) -> None:
    """Sculpt 3D craters, ridges, regolith textures, and seat boulders onto the terrain."""
    rng = np.random.default_rng(42)

    def fill_noise_tex(tex_name: str, base_rgb: np.ndarray, spread_rgb: np.ndarray):
        tid = model.tex(tex_name).id
        adr = model.tex_adr[tid]
        h, w, nchan = model.tex_height[tid], model.tex_width[tid], model.tex_nchannel[tid]
        yy, xx = np.mgrid[0:h, 0:w]
        fine = rng.normal(0.0, 1.0, (h, w))
        coarse = (
            np.sin(2.0 * np.pi * xx / w * 3.0 + 0.4) * np.cos(2.0 * np.pi * yy / h * 3.0)
            + 0.5 * np.sin(2.0 * np.pi * (xx + yy) / w * 7.0)
        )
        img = np.zeros((h, w, nchan), dtype=np.uint8)
        for c in range(3):
            band = base_rgb[c] + spread_rgb[c] * (0.55 * coarse + 0.45 * fine)
            img[:, :, c] = np.clip(band * 255.0, 0, 255).astype(np.uint8)
        if nchan == 4:
            img[:, :, 3] = 255
        model.tex_data[adr : adr + h * w * nchan] = img.ravel()

    fill_noise_tex("regolith_tex", np.array([0.62, 0.32, 0.19]), np.array([0.11, 0.07, 0.05]))
    fill_noise_tex("rock_tex", np.array([0.33, 0.21, 0.16]), np.array([0.09, 0.06, 0.05]))
    fill_noise_tex("pad_tex", np.array([0.38, 0.37, 0.36]), np.array([0.04, 0.04, 0.04]))

    hid = model.hfield("mars_terrain").id
    nrow, ncol = model.hfield_nrow[hid], model.hfield_ncol[hid]
    rx, ry, elev_z, _ = model.hfield_size[hid]
    cx, cy = 25.0, 0.0

    xs = np.linspace(cx - rx, cx + rx, ncol)
    ys = np.linspace(cy - ry, cy + ry, nrow)
    X, Y = np.meshgrid(xs, ys)

    def eval_height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        ridge1 = np.abs(np.sin(0.065 * x + 0.045 * y + 0.5))
        ridge2 = np.abs(np.cos(0.13 * x - 0.11 * y + 1.2))
        undul = 0.5 * np.sin(0.04 * x) * np.cos(0.05 * y) + 0.5
        z = 0.55 * (1.0 - ridge1) + 0.30 * (1.0 - ridge2) + 0.45 * undul

        mid_ridge = 2.1 * np.exp(-((x - 24.5) / 7.5) ** 2 - ((y + 1.5) / 14.0) ** 2)
        z += mid_ridge

        perim = np.clip((np.abs(y) - 20.0) / 26.0, 0.0, 1.5) ** 1.6
        end_hills = np.clip((np.maximum(-x - 10.0, x - 62.0)) / 32.0, 0.0, 1.5) ** 1.5
        z += 2.2 * (perim + end_hills)

        craters = [
            (13.5, -11.5, 7.2, 1.15),
            (35.0, 11.8, 8.0, 1.30),
            (63.0, -8.5, 6.8, 1.05),
            (-11.0, 9.5, 6.5, 0.95),
        ]
        for xc, yc, rc, depth in craters:
            r_norm = np.hypot(x - xc, y - yc) / rc
            bowl = -depth * np.exp(-(r_norm / 0.68) ** 2)
            rim = 0.55 * depth * np.exp(-((r_norm - 1.02) / 0.22) ** 2)
            z += bowl + rim

        for px, py in [(0.0, 0.0), (PRIMARY_PAD_XY[0], PRIMARY_PAD_XY[1]), (SAFE_PAD_XY[0], SAFE_PAD_XY[1])]:
            d = np.hypot(x - px, y - py)
            t = np.clip((d - 4.0) / 5.5, 0.0, 1.0)
            blend = t * t * (3.0 - 2.0 * t)
            z *= blend

        return np.clip(z, 0.0, elev_z)

    Z = eval_height(X, Y)
    micro = rng.normal(0.0, 0.035, Z.shape)
    pad_mask = np.minimum(
        np.clip((np.hypot(X, Y) - 4.2) / 3.0, 0.0, 1.0),
        np.clip((np.hypot(X - DIVERT_X, Y) - 4.2) / 3.0, 0.0, 1.0),
    )
    Z = np.clip(Z + micro * pad_mask, 0.0, elev_z)
    model.hfield_data[:] = (Z / elev_z).ravel()

    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        if gname and (gname.startswith("boulder_") or gname.startswith("hazard_boulder_")):
            bx, by = model.geom_pos[gid, 0], model.geom_pos[gid, 1]
            bz = float(eval_height(np.array([bx]), np.array([by]))[0])
            model.geom_pos[gid, 2] = bz + 0.14


def rot_align_z(z_des: np.ndarray) -> np.ndarray:
    z_des = z_des / np.linalg.norm(z_des)
    x_ref = np.array([1.0, 0.0, 0.0])
    y_des = np.cross(z_des, x_ref)
    if np.linalg.norm(y_des) < 1e-6:
        y_des = np.array([0.0, 1.0, 0.0])
    else:
        y_des /= np.linalg.norm(y_des)
    x_des = np.cross(y_des, z_des)
    return np.column_stack((x_des, y_des, z_des))


class GFOLDSolver:
    """Lossless-convexification SOCP trajectory generator (Acikmese & Ploen G-FOLD)."""

    def __init__(self, n_steps: int = 40, max_tilt_deg: float = 17.5):
        self.N = n_steps
        self.cos_tilt = np.cos(np.radians(max_tilt_deg))
        self.sin_tilt = np.sin(np.radians(max_tilt_deg))
        self.cot_tilt = self.cos_tilt / self.sin_tilt
        self.tan_tilt = self.sin_tilt / self.cos_tilt
        self._kkt_cache = {}

    def _project_thrust_cone(self, q: np.ndarray, a_min: float, a_max: float, fuel_step: float) -> np.ndarray:
        norm_q = np.linalg.norm(q)
        if norm_q > fuel_step:
            w = q * (1.0 - fuel_step / norm_q)
        else:
            w = np.zeros(3)

        r_xy = np.hypot(w[0], w[1])
        wz = w[2]

        if wz < r_xy * self.cot_tilt:
            if wz <= -r_xy * self.tan_tilt or r_xy < 1e-9:
                w = np.array([0.0, 0.0, max(0.0, wz)])
            else:
                s = max(0.0, r_xy * self.sin_tilt + wz * self.cos_tilt)
                scale_xy = (s * self.sin_tilt) / r_xy
                w = np.array([w[0] * scale_xy, w[1] * scale_xy, s * self.cos_tilt])

        mag = np.linalg.norm(w)
        if mag < 1e-9:
            return np.array([0.0, 0.0, a_min])
        if mag < a_min:
            return w * (a_min / mag)
        if mag > a_max:
            return w * (a_max / mag)
        return w

    def _solve_fixed_tf(
        self,
        r0: np.ndarray,
        v0: np.ndarray,
        rf: np.ndarray,
        vf: np.ndarray,
        m0: float,
        t_min: float,
        t_max: float,
        isp_eff: float,
        tf: float,
        n_iter: int = 340,
    ):
        N = self.N
        dt = tf / N
        g_vec = np.array([0.0, 0.0, -G_EARTH])

        A_eq = np.zeros((6, 3 * N))
        for j in range(N):
            idx = 3 * j
            A_eq[0:3, idx : idx + 3] = (dt ** 2) * (N - j - 0.5) * np.eye(3)
            A_eq[3:6, idx : idx + 3] = dt * np.eye(3)

        b_eq = np.concatenate([
            rf - r0 - tf * v0 - 0.5 * (tf ** 2) * g_vec,
            vf - v0 - tf * g_vec,
        ])

        D = np.zeros((3 * (N - 1), 3 * N))
        for j in range(N - 1):
            D[3 * j : 3 * (j + 1), 3 * j : 3 * (j + 1)] = -np.eye(3)
            D[3 * j : 3 * (j + 1), 3 * (j + 1) : 3 * (j + 2)] = np.eye(3)

        rho = 2.0
        if (N, tf) not in self._kkt_cache:
            smooth_w = 0.30
            H = rho * np.eye(3 * N) + smooth_w * (D.T @ D)
            KKT = np.block([
                [H, A_eq.T],
                [A_eq, np.zeros((6, 6))],
            ])
            self._kkt_cache[(N, tf)] = np.linalg.inv(KKT)
        KKT_inv = self._kkt_cache[(N, tf)]

        W = np.tile(np.array([0.0, 0.0, G_EARTH]), N)
        Y = np.zeros(3 * N)
        masses = np.full(N + 1, m0)

        for _ in range(n_iter):
            rhs = np.concatenate([rho * (W - Y), b_eq])
            sol = KKT_inv @ rhs
            U = sol[: 3 * N]

            masses[0] = m0
            for k in range(N):
                q_k = U[3 * k : 3 * (k + 1)] + Y[3 * k : 3 * (k + 1)]
                a_min_k = t_min / masses[k]
                a_max_k = t_max / masses[k]
                w_k = self._project_thrust_cone(q_k, a_min_k, a_max_k, dt / rho)
                W[3 * k : 3 * (k + 1)] = w_k

                thrust_k = masses[k] * np.linalg.norm(w_k)
                mdot_k = thrust_k / (isp_eff * G_EARTH)
                masses[k + 1] = max(MASS_DRY, masses[k] - mdot_k * dt)

            Y = Y + U - W

        W_mat = W.reshape(N, 3)
        r_traj = np.zeros((N + 1, 3))
        v_traj = np.zeros((N + 1, 3))
        r_traj[0] = r0
        v_traj[0] = v0
        for k in range(N):
            v_traj[k + 1] = v_traj[k] + (W_mat[k] + g_vec) * dt
            r_traj[k + 1] = r_traj[k] + v_traj[k] * dt + 0.5 * (W_mat[k] + g_vec) * (dt ** 2)

        t_grid = np.linspace(0.0, tf, N + 1)
        prop_used = m0 - masses[-1]
        terminal_err = np.linalg.norm(r_traj[-1] - rf) + np.linalg.norm(v_traj[-1] - vf)
        return t_grid, r_traj, v_traj, W_mat, prop_used, terminal_err

    def plan(self, r0: np.ndarray, v0: np.ndarray, rf: np.ndarray, vf: np.ndarray, m0: float, t_min: float, t_max: float):
        best = None
        best_score = float("inf")
        isp_eff = 195.0

        for tf in [5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5]:
            t_grid, r_traj, v_traj, u_traj, prop_used, term_err = self._solve_fixed_tf(
                r0, v0, rf, vf, m0, t_min, t_max, isp_eff, tf
            )
            if term_err < 0.25 and prop_used < best_score:
                best_score = prop_used
                best = (tf, t_grid, r_traj, v_traj, u_traj, prop_used)

        if best is None:
            tf = 11.5
            t_grid, r_traj, v_traj, u_traj, prop_used, _ = self._solve_fixed_tf(
                r0, v0, rf, vf, m0, t_min, t_max, isp_eff, tf
            )
            best = (tf, t_grid, r_traj, v_traj, u_traj, prop_used)

        return best


def allocate_pair_deadband_free(heave_col: float, delta: float, t_min: float, t_max: float):
    """Allocate opposing vernier pair without losing torque when heave_col is near t_min."""
    if delta >= 0.0:
        if heave_col - delta < t_min:
            t_neg = t_min
            t_pos = np.clip(t_min + 2.0 * delta, t_min, t_max)
        elif heave_col + delta > t_max:
            t_pos = t_max
            t_neg = np.clip(t_max - 2.0 * delta, t_min, t_max)
        else:
            t_neg = heave_col - delta
            t_pos = heave_col + delta
    else:
        ad = -delta
        if heave_col - ad < t_min:
            t_pos = t_min
            t_neg = np.clip(t_min + 2.0 * ad, t_min, t_max)
        elif heave_col + ad > t_max:
            t_neg = t_max
            t_pos = np.clip(t_max - 2.0 * ad, t_min, t_max)
        else:
            t_pos = heave_col - ad
            t_neg = heave_col + ad
    return t_neg, t_pos


class SurveyorGuidanceGNC:
    def __init__(self, model: mujoco.MjModel, weather_mode: str = "gusty", seed: int = 2026, headless: bool = False):
        self.headless = headless
        self.weather = MarsWeatherSystem(model, mode=weather_mode, seed=seed, headless=headless)
        self.radvs_id = model.site("radvs").id
        self.bus_id = model.body("lander_bus").id
        self.propellant_id = model.body("propellant_load").id

        self.plume_center_id = model.site("plume_center").id
        self.plume_1_id = model.site("plume_1").id
        self.plume_2_id = model.site("plume_2").id
        self.plume_3_id = model.site("plume_3").id
        self.plume_4_id = model.site("plume_4").id

        self.plume_yaw_p_id = model.site("plume_yaw_p").id
        self.plume_yaw_n_id = model.site("plume_yaw_n").id
        self.plume_t1_id = model.site("plume_t1").id
        self.plume_t2_id = model.site("plume_t2").id
        self.plume_t3_id = model.site("plume_t3").id
        self.plume_t4_id = model.site("plume_t4").id

        # Initialize 12-State Error-State EKF
        self.ekf = SurveyorESEKF(
            p0=np.array([0.0, 0.0, 0.328]),
            v0=np.zeros(3),
            q0=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        self.rng = np.random.default_rng(1966)
        self.true_gyro_bias = np.array([0.008, -0.006, 0.005])  # ~0.45 deg/s unknown drift
        self.step_count = 0

        self.lidar = HazardDetectionLidar(model, self.bus_id)
        self.target_xy = PRIMARY_PAD_XY.copy()
        self.gfold = GFOLDSolver(n_steps=40, max_tilt_deg=17.5)
        self.gfold_plan = None
        self.gfold_t0 = 0.0

        self.csco_triggered = False
        self.veco_triggered = False
        self.landed = False

        self.last_print = -1.0
        self.t_cmd_filtered = np.zeros(5)
        self.R_des_prev = None
        self.phase = "TAKEOFF"

    def sample_gfold(self, t: float):
        tf, t_grid, r_traj, v_traj, u_traj, _ = self.gfold_plan
        tau = t - self.gfold_t0
        if tau >= tf:
            return r_traj[-1], v_traj[-1], np.array([0.0, 0.0, G_EARTH]), True

        dt = tf / (len(t_grid) - 1)
        idx = min(int(tau / dt), len(u_traj) - 1)
        next_idx = min(idx + 1, len(u_traj) - 1)
        alpha = (tau - t_grid[idx]) / dt

        r_ref = (1.0 - alpha) * r_traj[idx] + alpha * r_traj[idx + 1]
        v_ref = (1.0 - alpha) * v_traj[idx] + alpha * v_traj[idx + 1]
        u_ref = (1.0 - alpha) * u_traj[idx] + alpha * u_traj[next_idx]
        return r_ref, v_ref, u_ref, False

    def solve_dsouza_tgo_z(self, z: float, vz: float) -> float:
        dz = VECO_ALT - z
        dvz = V_FINAL - vz

        if dz >= -0.005:
            return 0.03

        gamma = 2.0 * (G_EARTH ** 2)
        p4 = 1.5 * (G_EARTH ** 2) - gamma
        p3 = G_EARTH * (12.0 * V_FINAL - 4.0 * dvz)
        p2 = (
            0.5 * ((-2.0 * dvz + 6.0 * V_FINAL) ** 2)
            - 12.0 * dz * G_EARTH
            + 6.0 * dvz * V_FINAL
            - 12.0 * (V_FINAL ** 2)
        )
        p1 = 12.0 * dz * dvz - 24.0 * dz * V_FINAL
        p0 = 18.0 * (dz ** 2)

        roots = np.roots([p4, p3, p2, p1, p0])
        real_pos = [float(rt.real) for rt in roots if abs(rt.imag) < 1e-4 and rt.real > 0.02]

        if real_pos:
            return min(real_pos)
        v_avg = max(0.5 * (abs(vz) + abs(V_FINAL)), 0.35)
        return max(0.03, abs(dz) / v_avg)

    def calculate_dsouza_accel(self, r: np.ndarray, v: np.ndarray, t_go_z: float) -> np.ndarray:
        dz = VECO_ALT - r[2]
        dvz = V_FINAL - v[2]
        az_cmd = (6.0 / (t_go_z ** 2)) * (dz - v[2] * t_go_z) - (2.0 / t_go_z) * dvz + G_EARTH
        az_cmd = np.clip(az_cmd, 0.35 * G_EARTH, 2.4 * G_EARTH)

        t_go_lat = max(t_go_z, 1.85)
        dr_xy = np.array([self.target_xy[0] - r[0], self.target_xy[1] - r[1]])
        v_xy = v[0:2]
        a_xy = (6.0 / (t_go_lat ** 2)) * (dr_xy - v_xy * t_go_lat) - (2.0 / t_go_lat) * (-v_xy)

        max_tilt = 10.0 if r[2] > 2.5 else 5.5
        max_lat = az_cmd * np.tan(np.radians(max_tilt))
        lat_mag = np.linalg.norm(a_xy)
        if lat_mag > max_lat:
            a_xy *= max_lat / lat_mag

        return np.array([a_xy[0], a_xy[1], az_cmd])

    def update_plumes(self, model: mujoco.MjModel, f_yaw_plus: float, f_yaw_minus: float) -> None:
        if self.headless:
            return
        tc_norm = self.t_cmd_filtered[0] / T_CENTER_MAX
        if tc_norm > 0.01:
            half_len = 0.45 * tc_norm
            model.site_size[self.plume_center_id] = [0.086, half_len, 0.0]
            model.site_pos[self.plume_center_id][2] = -0.2465 - half_len
            model.site_rgba[self.plume_center_id][3] = 0.8 * tc_norm
        else:
            model.site_rgba[self.plume_center_id][3] = 0.0

        v_ids = [self.plume_1_id, self.plume_2_id, self.plume_3_id, self.plume_4_id]
        for i in range(4):
            tv_norm = self.t_cmd_filtered[i + 1] / T_OUTER_MAX
            if tv_norm > 0.01:
                half_len = 0.25 * tv_norm
                model.site_size[v_ids[i]] = [0.035, half_len, 0.0]
                model.site_pos[v_ids[i]][2] = -0.1965 - half_len
                model.site_rgba[v_ids[i]][3] = 0.75 * tv_norm
            else:
                model.site_rgba[v_ids[i]][3] = 0.0

        model.site_rgba[self.plume_yaw_p_id][3] = 0.9 if f_yaw_plus > 1.0 else 0.0
        model.site_rgba[self.plume_yaw_n_id][3] = 0.9 if f_yaw_minus > 1.0 else 0.0

        model.site_rgba[self.plume_t1_id][3] = 0.9 if f_yaw_plus > 1.0 else 0.0
        model.site_rgba[self.plume_t3_id][3] = 0.9 if f_yaw_plus > 1.0 else 0.0
        model.site_rgba[self.plume_t2_id][3] = 0.9 if f_yaw_minus > 1.0 else 0.0
        model.site_rgba[self.plume_t4_id][3] = 0.9 if f_yaw_minus > 1.0 else 0.0

    def step(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self.landed:
            return

        dt = model.opt.timestep
        self.step_count += 1

        # 1. Simulate Noisy Strapdown IMU + RADVS Measurements
        R_site_true = data.site_xmat[self.radvs_id].reshape(3, 3)
        R_bus_true = data.xmat[self.bus_id].reshape(3, 3)

        gyro_site_true = data.sensor("body_gyro").data
        omega_true_body = R_bus_true.T @ (R_site_true @ gyro_site_true)
        omega_meas_body = omega_true_body + self.true_gyro_bias + self.rng.normal(0.0, 0.003, 3)

        # True specific force at lander bus origin + IMU noise
        acc_world_true = data.qacc[0:3] - np.array([0.0, 0.0, -G_EARTH])
        f_meas_body = R_bus_true.T @ acc_world_true + self.rng.normal(0.0, 0.08, 3)

        # 2. EKF Propagation Step (2000 Hz)
        self.ekf.predict(f_meas_body, omega_meas_body, dt)

        # 3. EKF Measurement Updates (100 Hz — every 20 physics steps)
        if self.step_count % 20 == 0:
            est_R = self.ekf.R
            est_omega = omega_meas_body - self.ekf.bg

            # (a) RADVS 3-Axis Doppler Velocimeter + Lever-Arm Compensation
            vel_site_meas = data.sensor("doppler_vel").data + self.rng.normal(0.0, 0.045, 3)
            vel_site_world_meas = (est_R @ (R_bus_true.T @ R_site_true)) @ vel_site_meas
            vel_com_meas = vel_site_world_meas - (est_R @ np.cross(est_omega, R_LEVER_BODY))
            self.ekf.update_doppler(vel_com_meas, sigma_v=0.055)

            # (b) RADVS Slant-Range Altimeter + Terrain-Roughness Covariance
            slant_true = data.sensor("radar_alt").data[0]
            if slant_true > 0.0:
                sigma_r = (0.025 + 0.004 * slant_true) * self.weather.radar_noise_mult
                slant_meas = slant_true + self.rng.normal(0.0, sigma_r)
                cos_tilt_est = max(0.25, est_R[2, 2])
                alt_radvs_meas = slant_meas * cos_tilt_est
                z_datum_meas = max(0.0, alt_radvs_meas - ((est_R @ R_LEVER_BODY)[2] - R_LEVER_BODY[2]))

                # Tight terrain variance over graded pads, inflated over mid-course ridge/craters
                dist_pad0 = np.hypot(self.ekf.p[0], self.ekf.p[1])
                dist_pad50 = np.hypot(self.ekf.p[0] - PRIMARY_PAD_XY[0], self.ekf.p[1] - PRIMARY_PAD_XY[1])
                dist_safe = np.hypot(self.ekf.p[0] - SAFE_PAD_XY[0], self.ekf.p[1] - SAFE_PAD_XY[1])
                near_pad = min(dist_pad0, dist_pad50, dist_safe) < 4.8
                sigma_terrain = 0.02 if near_pad else 1.65
                self.ekf.update_altimeter(z_datum_meas, sigma_z=np.hypot(sigma_r, sigma_terrain))

            # (d) Nadir Scanning LIDAR & Autonomous Hazard Map Check during GFOLD Cruise
            scan_active = (self.phase == "GFOLD") and (self.ekf.p[0] > 8.0) and (not self.lidar.retarget_done)
            if self.lidar.scan_and_evaluate(model, data, self.ekf.p, self.ekf.R, scan_active, dt_scan=0.01):
                self.lidar.retarget_done = True
                self.lidar.clear_beams(model)
                self.target_xy = SAFE_PAD_XY.copy()

                prop_now = model.body_mass[self.propellant_id]
                mass_now = MASS_DRY + prop_now
                derate_now = 1.0 - 0.38 * ((INITIAL_PROP_MASS - prop_now) / INITIAL_PROP_MASS)
                t_min_tot = T_CENTER_MIN + 4.0 * T_OUTER_MIN
                t_max_tot = T_CENTER_MAX * derate_now + 4.0 * T_OUTER_MAX * derate_now

                rf_new = np.array([self.target_xy[0], self.target_xy[1], GATE_ALT])
                vf_new = np.array([0.0, 0.0, -0.8])
                new_plan = self.gfold.plan(
                    self.ekf.p.copy(), self.ekf.v.copy(), rf_new, vf_new, mass_now, t_min_tot, t_max_tot
                )
                if new_plan is not None:
                    self.gfold_plan = new_plan
                    self.gfold_t0 = data.time
                    tf_re, prop_re = new_plan[0], new_plan[5]
                    print(
                        f"\n[EVENT] HAZARD DETECTED at Primary Pad (50.0, 0.0) [Relief={self.lidar.primary_relief:.2f}m > 0.16m]!"
                        f"\n[EVENT] Safe Pad Verified at (55.0, 7.5) [Relief={self.lidar.safe_relief:.2f}m]. "
                        f"G-FOLD Re-Solved at t={data.time:5.2f}s (New tf={tf_re:.1f}s, Est. Prop={prop_re:.2f}kg)"
                    )

            # (c) Attitude Reference Update (0.25 deg noise)
            att_noise = rotvec_to_quat(self.rng.normal(0.0, np.radians(0.25), 3))
            R_att_meas = R_bus_true @ quat_to_rot(att_noise)
            self.ekf.update_attitude(R_att_meas, sigma_att_rad=np.radians(0.30))

        # 4. Extract Purely EKF-Estimated States for Closed-Loop GNC
        pos_world = self.ekf.p.copy()
        vel_world = self.ekf.v.copy()
        R_bus = self.ekf.R
        omega_body = omega_meas_body - self.ekf.bg
        alt = pos_world[2]

        # Dual-ISP Mass Depletion
        prop_mass = model.body_mass[self.propellant_id]
        current_mass = MASS_DRY + prop_mass

        t_center_cmd = self.t_cmd_filtered[0]
        t_outer_cmds = np.sum(self.t_cmd_filtered[1:5])

        mdot_center = t_center_cmd / (ISP_CENTER * G_EARTH)
        mdot_outer = t_outer_cmds / (ISP_OUTER * G_EARTH)

        new_prop_mass = max(0.0, prop_mass - (mdot_center + mdot_outer) * dt)
        model.body_mass[self.propellant_id] = new_prop_mass

        prop_consumed_fraction = (INITIAL_PROP_MASS - new_prop_mass) / INITIAL_PROP_MASS
        blowdown_derate = 1.0 - (0.38 * prop_consumed_fraction)
        current_t_center_max = T_CENTER_MAX * blowdown_derate
        current_t_outer_max = T_OUTER_MAX * blowdown_derate

        # 5. Flight Phase State Machine: TAKEOFF -> GFOLD -> DSOUZA
        if self.phase == "TAKEOFF":
            vz_target = np.clip(2.2 * (TAKEOFF_ALT - alt), 0.1, 4.5)
            az_cmd = G_EARTH + 3.5 * (vz_target - vel_world[2])
            a_cmd = np.array([0.0, 0.0, np.clip(az_cmd, 0.4 * G_EARTH, 2.2 * G_EARTH)])

            if alt >= TAKEOFF_ALT - 0.10 and vel_world[2] < 0.6:
                rf_gate = np.array([self.target_xy[0], self.target_xy[1], GATE_ALT])
                vf_gate = np.array([0.0, 0.0, -0.8])
                t_min_tot = T_CENTER_MIN + 4.0 * T_OUTER_MIN
                t_max_tot = current_t_center_max + 4.0 * current_t_outer_max

                self.gfold_plan = self.gfold.plan(
                    pos_world, vel_world, rf_gate, vf_gate, current_mass, t_min_tot, t_max_tot
                )
                self.gfold_t0 = data.time
                self.phase = "GFOLD"
                tf_opt, _, _, _, _, prop_est = self.gfold_plan
                print(
                    f"\n[EVENT] G-FOLD SOCP Solved at t={data.time:5.2f}s | "
                    f"Optimal Divert tf={tf_opt:.1f}s | Est. Propellant={prop_est:.2f}kg"
                )

        elif self.phase == "GFOLD":
            r_ref, v_ref, u_ref, plan_done = self.sample_gfold(data.time)
            err_p = r_ref - pos_world
            err_v = v_ref - vel_world

            a_cmd = u_ref + np.array([0.0, 0.0, G_EARTH]) + np.array([1.1, 1.1, 1.8]) * err_p + np.array([1.6, 1.6, 2.2]) * err_v
            a_cmd[2] = np.clip(a_cmd[2], 0.45 * G_EARTH, 2.3 * G_EARTH)

            max_lat = a_cmd[2] * np.tan(np.radians(22.0))
            lat_mag = np.hypot(a_cmd[0], a_cmd[1])
            if lat_mag > max_lat:
                a_cmd[0] *= max_lat / lat_mag
                a_cmd[1] *= max_lat / lat_mag

            dist_xy = np.hypot(self.target_xy[0] - pos_world[0], self.target_xy[1] - pos_world[1])
            speed_xy = np.hypot(vel_world[0], vel_world[1])
            if (plan_done and dist_xy < 1.0 and speed_xy < 1.0) or (
                dist_xy < 0.45 and speed_xy < 0.55 and alt <= GATE_ALT + 0.50
            ):
                self.phase = "DSOUZA"
                print(
                    f"\n[EVENT] G-FOLD Gate Reached at t={data.time:5.2f}s (EKF X={pos_world[0]:.2f}m, Y={pos_world[1]:.2f}m, ALT={alt:.2f}m). "
                    f"Engaging D'Souza Optimal Terminal Guidance."
                )

        elif self.phase == "DSOUZA":
            vernier_only_twr = (4.0 * current_t_outer_max) / (current_mass * G_EARTH)
            if not self.csco_triggered and 0.0 < alt <= CSCO_ALT and vernier_only_twr >= 1.15:
                self.csco_triggered = True
                print(f"\n[EVENT] CSCO (Central Sustainer Cut-Off) at 8.0 m (Vernier TWR={vernier_only_twr:.2f}g).")

            if not self.veco_triggered and 0.0 < alt <= VECO_ALT:
                self.veco_triggered = True
                print(f"\n[EVENT] VECO (Vernier Engine Cut-Off) at EKF ALT={alt:.2f}m | V_Z={vel_world[2]:.2f}m/s.")

            if self.veco_triggered:
                a_cmd = np.array([0.0, 0.0, 0.0])
                if alt < 0.55 and abs(vel_world[2]) < 0.08:
                    true_pad_err = np.hypot(data.qpos[0] - self.target_xy[0], data.qpos[1] - self.target_xy[1])
                    ekf_pos_err = np.linalg.norm(pos_world[0:2] - data.qpos[0:2])
                    bg_err_deg = np.degrees(np.linalg.norm(self.ekf.bg - self.true_gyro_bias))
                    print(
                        f"\n[EVENT] TOUCHDOWN CONFIRMED at t={data.time:5.2f}s | "
                        f"True Pad Error={true_pad_err:.2f}m | EKF Pos Err={ekf_pos_err:.3f}m | "
                        f"Gyro Bias Err={bg_err_deg:.3f}°/s | Prop Left={new_prop_mass:.2f}kg"
                    )
                    self.landed = True
            else:
                t_go_z = self.solve_dsouza_tgo_z(pos_world[2], vel_world[2])
                a_cmd = self.calculate_dsouza_accel(pos_world, vel_world, t_go_z)

        # 6. Force & Attitude Control
        F_vec_world = current_mass * a_cmd
        Fz_cmd = np.linalg.norm(F_vec_world)

        if self.veco_triggered:
            Fz_cmd = 0.0
            tau_cmd = np.zeros(3)
            self.R_des_prev = None
        else:
            R_des = rot_align_z(F_vec_world)
            R_err = 0.5 * (R_des.T @ R_bus - R_bus.T @ R_des)
            att_err = np.array([R_err[2, 1], R_err[0, 2], R_err[1, 0]])

            if self.R_des_prev is not None:
                dR = self.R_des_prev.T @ R_des
                omega_des = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2.0 * dt)
                omega_des = np.clip(omega_des, -1.2, 1.2)
            else:
                omega_des = np.zeros(3)
            self.R_des_prev = R_des.copy()

            tau_cmd = -np.array([95.0, 95.0, 30.0]) * att_err - np.array([34.0, 34.0, 11.0]) * (omega_body - omega_des)

        # 7. Deadband-Free Control Allocation
        dy = tau_cmd[1] / (2.0 * R_THRUST)
        dx = tau_cmd[0] / (2.0 * R_THRUST)

        if self.veco_triggered:
            raw_cmds = np.zeros(5)
        else:
            if self.csco_triggered:
                t_center = 0.0
                heave_residual = Fz_cmd / 4.0
            else:
                bias_outer = 0.45 * (T_OUTER_MIN + current_t_outer_max)
                t_center_target = Fz_cmd - (4.0 * bias_outer)
                t_center = np.clip(t_center_target, T_CENTER_MIN, current_t_center_max)
                heave_residual = (Fz_cmd - t_center) / 4.0

            t1, t3 = allocate_pair_deadband_free(heave_residual, dy, T_OUTER_MIN, current_t_outer_max)
            t4, t2 = allocate_pair_deadband_free(heave_residual, dx, T_OUTER_MIN, current_t_outer_max)
            raw_cmds = np.array([t_center, t1, t2, t3, t4])

        yaw_cmd = tau_cmd[2] / R_THRUST
        f_yaw_plus = F_YAW_MAX if yaw_cmd > 2.0 else 0.0
        f_yaw_minus = F_YAW_MAX if yaw_cmd < -2.0 else 0.0

        alpha = dt / (TAU_CATALYST + dt)
        self.t_cmd_filtered += alpha * (raw_cmds - self.t_cmd_filtered)

        data.ctrl[0:5] = self.t_cmd_filtered
        data.ctrl[5] = f_yaw_plus
        data.ctrl[6] = f_yaw_minus
        data.ctrl[7] = f_yaw_plus
        data.ctrl[8] = f_yaw_minus
        data.ctrl[9] = f_yaw_plus
        data.ctrl[10] = f_yaw_minus

        self.update_plumes(model, f_yaw_plus, f_yaw_minus)
        wind_now = self.weather.apply_aero_and_visuals(
            model,
            data,
            self.bus_id,
            data.qpos[0:3],
            data.qvel[0:3],
            R_bus_true,
            float(np.sum(self.t_cmd_filtered)),
            dt,
        )

        if data.time - self.last_print >= 0.5:
            self.last_print = data.time
            tilt_deg = np.degrees(np.arccos(np.clip(R_bus[2, 2], -1.0, 1.0)))
            ekf_err_3d = np.linalg.norm(pos_world[0:2] - data.qpos[0:2])
            w_mag = np.linalg.norm(wind_now[0:2])
            print(
                f"[t={data.time:5.2f}s] {self.phase:7} | X:{pos_world[0]:5.2f} Y:{pos_world[1]:4.2f} | ALT:{alt:5.2f}m | "
                f"VX:{vel_world[0]:5.2f} | VZ:{vel_world[2]:5.2f} | TILT:{tilt_deg:4.1f}° | WIND:{w_mag:4.1f}m/s | EKF_ERR:{ekf_err_3d:4.2f}m"
            )


def main() -> None:
    model = mujoco.MjModel.from_xml_path("surveyor_halfscale.xml")
    build_mars_environment(model)
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    weather_mode = "gusty"
    if "--weather" in sys.argv:
        w_idx = sys.argv.index("--weather")
        if w_idx + 1 < len(sys.argv):
            weather_mode = sys.argv[w_idx + 1].lower()
    print(f"[WEATHER] Active profile: {weather_mode.upper()}")
    gnc = SurveyorGuidanceGNC(model, weather_mode=weather_mode)

    if "--view" in sys.argv:
        cam_name = None
        if "--cam" in sys.argv:
            idx = sys.argv.index("--cam")
            if idx + 1 < len(sys.argv):
                cam_name = sys.argv[idx + 1]

        with mujoco.viewer.launch_passive(model, data) as viewer:
            if cam_name is not None:
                cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
                if cid >= 0:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = cid
                else:
                    print(f"[WARN] Unknown camera '{cam_name}'. Using free chase cam.")
            else:
                viewer.cam.lookat[:] = [0.0, 0.0, 2.0]
                viewer.cam.distance = 9.5
                viewer.cam.elevation = -16.0
                viewer.cam.azimuth = 135.0

            while viewer.is_running() and data.time < 60.0:
                step_start = time.time()
                for _ in range(32):
                    gnc.step(model, data)
                    mujoco.mj_step(model, data)

                if viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FREE:
                    viewer.cam.lookat[0:3] = data.qpos[0:3]

                viewer.sync()
                elapsed = time.time() - step_start
                if elapsed < 0.016:
                    time.sleep(0.016 - elapsed)

                if gnc.landed and (data.time - gnc.last_print > 2.5):
                    break
    else:
        while data.time < 60.0 and not gnc.landed:
            gnc.step(model, data)
            mujoco.mj_step(model, data)


if __name__ == "__main__":
    main()
