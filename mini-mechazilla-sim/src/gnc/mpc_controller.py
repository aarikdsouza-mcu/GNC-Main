import numpy as np


class RecedingHorizonMPC:
    def __init__(self, booster, dt=0.05, H=15):
        self.booster = booster
        self.dt = dt
        self.H = H
        self.z_ign_nom = 112.0
        self._a_cmd_filt = np.array([0.0, 0.0, booster.g0])

    def solve_landing_accel(
        self,
        state: dict,
        p_target: np.ndarray,
        powered: bool,
        hover: bool = False,
    ) -> np.ndarray:
        t = float(state.get("t", state.get("time", 0.0)))
        pos = np.array(state["pos"])
        vel = np.array(state["vel"])
        mass = float(state.get("mass_kg", self.booster.m_dry + 16.0))
        speed = float(np.linalg.norm(vel))
        q_dyn = float(state.get("q_dyn", 0.5 * 1.225 * speed * speed))
        omega_B = np.array(state["omega_B"])
        R_IB = np.array(state["R_IB"])
        z_B = R_IB[:, 2]

        fin_max_smooth = getattr(self.booster, "fin_max_rad", 0.35)
        tvc_max = getattr(self.booster, "gimbal_max_rad", 0.21)
        t_min = getattr(self.booster, "t_min", 220.0)
        t_max = getattr(self.booster, "t_max", 800.0)

        if not powered:
            ramp = float(np.clip((t - 0.2) / 1.5, 0.0, 1.0))
            dz_ign = max(pos[2] - self.z_ign_nom, 2.0)
            vz_down = max(-vel[2], 6.0)
            t_go_glide = float(np.clip(dz_ign / vz_down, 1.0, 16.0))

            lat_err = p_target[:2] - pos[:2]
            a_lat_des = ramp * ((5.0 * lat_err) / (t_go_glide**2) - (3.2 * vel[:2]) / t_go_glide)
            a_lat_des = np.clip(a_lat_des, -3.5, 3.5)

            vec_des = np.array([a_lat_des[0], a_lat_des[1], self.booster.g0])
            z_des = vec_des / np.linalg.norm(vec_des)
            att_err_B = R_IB.T @ np.cross(z_B, z_des)

            q_scale_glide = float(np.clip(q_dyn / 120.0, 0.15, 1.0))
            fin_x_raw = float(np.clip(q_scale_glide * (2.20 * att_err_B[0] - 2.60 * omega_B[0]), -fin_max_smooth, fin_max_smooth))
            fin_y_raw = float(np.clip(q_scale_glide * (2.20 * att_err_B[1] - 2.60 * omega_B[1]), -fin_max_smooth, fin_max_smooth))

            self._a_cmd_filt = np.array([0.0, 0.0, self.booster.g0])
            return np.array([0.0, 0.0, 0.0, fin_x_raw, fin_y_raw, 0.0, 0.0, 0.0])

        r_lat_err = p_target[:2] - pos[:2]

        if hover:
            a_lat = np.clip(1.25 * r_lat_err - 2.15 * vel[:2], -2.5, 2.5)
            z_err = float(p_target[2] - pos[2])
            vz_ref = float(np.clip(1.8 * z_err, -0.35, 0.35))
            a_z = self.booster.g0 + 3.4 * (vz_ref - vel[2]) + 1.5 * z_err
            a_z = float(np.clip(a_z, 0.55 * self.booster.g0, 1.65 * self.booster.g0))
        else:
            dz = max(pos[2] - p_target[2], 0.0)
            lat_scale = float(np.clip(dz / 0.25, 0.45, 1.0))
            a_lat = lat_scale * (0.55 * r_lat_err - 1.45 * vel[:2])
            a_lat = np.clip(a_lat, -3.5, 3.5)

            a_brake = 4.3
            vz_ref = -float(np.clip(np.sqrt(2.0 * a_brake * dz), 0.15, 35.0))
            a_ff = a_brake * float(np.tanh(dz / 0.15))
            a_z = self.booster.g0 + a_ff + 4.2 * (vz_ref - vel[2])
            a_z = float(np.clip(a_z, 0.45 * self.booster.g0, 1.95 * self.booster.g0))

        a_des = np.array([a_lat[0], a_lat[1], a_z])
        self._a_cmd_filt = 0.25 * self._a_cmd_filt + 0.75 * a_des

        a_mag = float(np.linalg.norm(self._a_cmd_filt))
        T_cmd = float(np.clip(mass * a_mag, t_min, t_max))

        z_des = self._a_cmd_filt / max(a_mag, 1e-3)
        att_err_B = R_IB.T @ np.cross(z_B, z_des)

        delta_x_raw = float(np.clip(-3.4 * att_err_B[0] + 1.5 * omega_B[0], -tvc_max, tvc_max))
        delta_y_raw = float(np.clip(-3.4 * att_err_B[1] + 1.5 * omega_B[1], -tvc_max, tvc_max))

        fin_x_raw = float(np.clip(1.2 * att_err_B[0] - 2.2 * omega_B[0], -fin_max_smooth, fin_max_smooth))
        fin_y_raw = float(np.clip(1.2 * att_err_B[1] - 2.2 * omega_B[1], -fin_max_smooth, fin_max_smooth))

        return np.array([T_cmd, delta_x_raw, delta_y_raw, fin_x_raw, fin_y_raw, 0.0, 0.0, 0.0])
