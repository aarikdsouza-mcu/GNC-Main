import math
from collections import deque


class GuidanceSystem:
    def __init__(self, mode: str, nominal_lag_ms: int = 10):
        self.mode = mode
        self.nominal_lag_ms = nominal_lag_ms
        self.roll_angle_cmd = 0.0
        self.last_step_idx = -1
        self.step_changed = False

        # Manual pilot state (Arrow keys + Q/E roll)
        self.man_y = 0.0
        self.man_z = 2.00
        self.man_vy = 0.0
        self.man_vz = 0.0
        self.man_roll_rate = 0.0

        self.waypoints = (
            (0.00, 2.00), (0.22, 2.08), (-0.22, 1.94), (0.25, 2.06),
            (-0.25, 1.96), (0.00, 2.12), (0.20, 1.92), (-0.20, 2.08),
        )

    def nudge_manual(self, dy=0.0, dz=0.0, droll=0.0, reset=False):
        if reset:
            self.man_y, self.man_z = 0.0, 2.00
            self.man_vy, self.man_vz = 0.0, 0.0
            self.roll_angle_cmd = 0.0
            self.man_roll_rate = 0.0
            self.step_changed = True
            return
        self.man_y = max(-4.0, min(4.0, self.man_y + dy))
        self.man_z = max(0.4, min(4.5, self.man_z + dz))
        self.roll_angle_cmd += droll

    def update(self, t: float, dt: float):
        self.step_changed = False
        x_t = 1.50
        y_t, z_t = 0.0, 2.00
        vy_t, vz_t = 0.0, 0.0
        ay_ff, az_ff = 0.0, 0.0
        w_roll_des = 0.0
        lag_ms = self.nominal_lag_ms

        if self.mode == "MANUAL":
            y_t, z_t = self.man_y, self.man_z
            w_roll_des = self.man_roll_rate
            self.roll_angle_cmd += w_roll_des * dt

        elif self.mode == "STEP_SNAP":
            step_idx = int(t / 0.85)
            if step_idx != self.last_step_idx:
                self.last_step_idx = step_idx
                self.step_changed = True
            y_t, z_t = self.waypoints[step_idx % len(self.waypoints)]

        else:
            ramp_dur = 1.5
            ramp = min(1.0, t / ramp_dur)
            ramp_dot = (1.0 / ramp_dur) if t < ramp_dur else 0.0
            speed_mult = min(1.0, 0.6 + 0.15 * t) if self.mode == "LAG_SWEEP" else 1.0
            if self.mode == "LAG_SWEEP":
                lag_ms = min(240, int(t * 3.0))

            A_y_max, A_z_max = 1.75 * speed_mult, 0.64 * speed_mult
            w_y, w_z = 1.80, 2.40
            A_y, A_z = A_y_max * ramp, A_z_max * ramp
            A_y_dot, A_z_dot = A_y_max * ramp_dot, A_z_max * ramp_dot

            sin_y, cos_y = math.sin(w_y * t), math.cos(w_y * t)
            sin_z, cos_z = math.sin(w_z * t), math.cos(w_z * t)

            y_t = A_y * sin_y
            z_t = 2.00 + A_z * sin_z
            vy_t = A_y_dot * sin_y + A_y * w_y * cos_y
            vz_t = A_z_dot * sin_z + A_z * w_z * cos_z
            ay_ff = 2.0 * A_y_dot * w_y * cos_y - A_y * (w_y * w_y) * sin_y
            az_ff = 2.0 * A_z_dot * w_z * cos_z - A_z * (w_z * w_z) * sin_z

            if self.mode == "BARREL_ROLL":
                roll_ramp = min(1.0, max(0.0, (t - 1.0) / 0.8))
                w_roll_des = math.pi * roll_ramp
                self.roll_angle_cmd += w_roll_des * dt

        return (x_t, y_t, z_t, vy_t, vz_t, ay_ff, az_ff,
                self.roll_angle_cmd, w_roll_des, lag_ms)


class NavigationEstimator:
    def __init__(self, divert_pwm_hz: float, infinite_gas: bool = True):
        self.initial_mass = 10.00
        self.div_n2 = 2.16
        self.acs_n2 = 0.27
        self.current_mass = 10.00
        self.divert_pwm_hz = divert_pwm_hz
        self.infinite_gas = infinite_gas

    def predict_state(self, py, pz, vy, vz, ay_prev, az_prev, lag_ms):
        t_lead = (lag_ms * 0.001) + (0.5 / self.divert_pwm_hz)
        py_p = py + vy * t_lead + 0.5 * ay_prev * (t_lead * t_lead)
        pz_p = pz + vz * t_lead + 0.5 * az_prev * (t_lead * t_lead)
        return py_p, pz_p, vy + ay_prev * t_lead, vz + az_prev * t_lead

    def update_mass(self, cmds, dt):
        if self.infinite_gas:
            return self.initial_mass
        div_on = cmds[0] + cmds[1] + cmds[2] + cmds[3]
        acs_on = cmds[4] + cmds[5] + cmds[6] + cmds[7] + cmds[8] + cmds[9]
        self.div_n2 = max(0.0, self.div_n2 - 0.235 * div_on * dt)
        self.acs_n2 = max(0.0, self.acs_n2 - 0.0063 * acs_on * dt)
        self.current_mass = 7.57 + self.div_n2 + self.acs_n2
        return self.current_mass


class FlightController:
    def __init__(self, mode: str, div_hz: float = 80.0, acs_hz: float = 120.0):
        self.T_div = 1.0 / div_hz
        self.T_acs = 1.0 / acs_hz
        self.int_y = 0.0
        self.int_z = 0.0
        self.ay_prev = 0.0
        self.az_prev = 0.0
        self.cmd_ring = deque([[0.0] * 10 for _ in range(250)], maxlen=250)

        if mode in ("STEP_SNAP", "MANUAL"):
            self.kp_y, self.kd_y, self.ki_y = 95.0, 20.5, 35.0
            self.kp_z, self.kd_z, self.ki_z = 100.0, 21.0, 40.0
        else:
            self.kp_y, self.kd_y, self.ki_y = 56.0, 17.5, 40.0
            self.kp_z, self.kd_z, self.ki_z = 62.0, 18.5, 45.0

    def reset_integrators(self):
        self.int_y *= 0.2
        self.int_z *= 0.2

    def compute_actuators(self, t, dt, mass, state, guidance, nav):
        px, py, pz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz = state
        _, y_t, z_t, vy_t, vz_t, ay_ff, az_ff, roll_cmd, w_roll_des, lag_ms = guidance

        py_p, pz_p, vy_p, vz_p = nav.predict_state(
            py, pz, vy, vz, self.ay_prev, self.az_prev, lag_ms
        )

        err_y, err_z = y_t - py_p, z_t - pz_p
        self.int_y = max(-0.35, min(0.35, self.int_y * 0.998 + err_y * dt))
        self.int_z = max(-0.35, min(0.35, self.int_z * 0.998 + err_z * dt))

        ax_des = 6.0 * (0.0 - px) - 4.0 * vx
        ay_des = ay_ff + self.kp_y * err_y + self.kd_y * (vy_t - vy_p) + self.ki_y * self.int_y
        az_des = 9.81 + az_ff + self.kp_z * err_z + self.kd_z * (vz_t - vz_p) + self.ki_z * self.int_z

        self.ay_prev = ay_des
        self.az_prev = az_des - 9.81

        fx_w, fy_w, fz_w = mass * ax_des, mass * ay_des, mass * az_des
        r01 = 2.0 * (qx*qy - qz*qw)
        r02 = 2.0 * (qx*qz + qy*qw)
        r11 = 1.0 - 2.0 * (qx*qx + qz*qz)
        r12 = 2.0 * (qy*qz - qx*qw)
        r21 = 2.0 * (qy*qz + qx*qw)
        r22 = 1.0 - 2.0 * (qx*qx + qy*qy)

        fy_b = r01 * fx_w + r11 * fy_w + r21 * fz_w
        fz_b = r02 * fx_w + r12 * fy_w + r22 * fz_w

        ph_d = (t % self.T_div) / self.T_div
        d_down  = min(1.0, max(0.0,  fz_b) / 150.0)
        d_up    = min(1.0, max(0.0, -fz_b) / 150.0)
        d_right = min(1.0, max(0.0,  fy_b) / 150.0)
        d_left  = min(1.0, max(0.0, -fy_b) / 150.0)

        if nav.div_n2 > 0.0:
            u_down  = 1.0 if (d_down >= 0.96 or (d_down >= 0.04 and ph_d < d_down)) else 0.0
            u_up    = 1.0 if (d_up >= 0.96 or (d_up >= 0.04 and ph_d < d_up)) else 0.0
            u_left  = 1.0 if (d_left >= 0.96 or (d_left >= 0.04 and ph_d < d_left)) else 0.0
            u_right = 1.0 if (d_right >= 0.96 or (d_right >= 0.04 and ph_d < d_right)) else 0.0
        else:
            u_down = u_up = u_left = u_right = 0.0

        pitch_trim = max(-0.08, min(0.08, ax_des / 9.81))
        cr, sr = math.cos(0.5 * roll_cmd), math.sin(0.5 * roll_cmd)
        cp, sp = math.cos(0.5 * pitch_trim), math.sin(0.5 * pitch_trim)
        w0, x0, y0, z0 = cr * cp, sr * cp, cr * sp, -sr * sp

        qe_w =  qw*w0 + qx*x0 + qy*y0 + qz*z0
        qe_x =  qw*x0 - qx*w0 - qy*z0 + qz*y0
        qe_y =  qw*y0 + qx*z0 - qy*w0 - qz*x0
        qe_z =  qw*z0 - qx*y0 + qy*x0 - qz*w0
        sgn = 2.0 if qe_w >= 0.0 else -2.0

        tau_x = 12.0 * (sgn * qe_x) + 2.6 * (w_roll_des - wx)
        tau_y = 14.0 * (sgn * qe_y) - 2.8 * wy
        tau_z = 14.0 * (sgn * qe_z) - 2.8 * wz

        f_roll, f_pitch, f_yaw = tau_x / 0.115, tau_y / 0.18, tau_z / 0.18

        ph_a = (t % self.T_acs) / self.T_acs
        a_pu = min(1.0, max(0.0,  f_pitch) / 4.0)
        a_pd = min(1.0, max(0.0, -f_pitch) / 4.0)
        a_yl = min(1.0, max(0.0, -f_yaw)   / 4.0)
        a_yr = min(1.0, max(0.0,  f_yaw)   / 4.0)
        a_rc = min(1.0, max(0.0, -f_roll)  / 4.0)
        a_rk = min(1.0, max(0.0,  f_roll)  / 4.0)

        if nav.acs_n2 > 0.0:
            u_pu = 1.0 if (a_pu >= 0.96 or (a_pu >= 0.04 and ph_a < a_pu)) else 0.0
            u_pd = 1.0 if (a_pd >= 0.96 or (a_pd >= 0.04 and ph_a < a_pd)) else 0.0
            u_yl = 1.0 if (a_yl >= 0.96 or (a_yl >= 0.04 and ph_a < a_yl)) else 0.0
            u_yr = 1.0 if (a_yr >= 0.96 or (a_yr >= 0.04 and ph_a < a_yr)) else 0.0
            u_rc = 1.0 if (a_rc >= 0.96 or (a_rc >= 0.04 and ph_a < a_rc)) else 0.0
            u_rk = 1.0 if (a_rk >= 0.96 or (a_rk >= 0.04 and ph_a < a_rk)) else 0.0
        else:
            u_pu = u_pd = u_yl = u_yr = u_rc = u_rk = 0.0

        self.cmd_ring.append([u_down, u_up, u_left, u_right, u_pu, u_pd, u_yl, u_yr, u_rc, u_rk])
        return self.cmd_ring[249 - lag_ms]
