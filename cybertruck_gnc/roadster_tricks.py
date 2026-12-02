import math
import time
import numpy as np
import mujoco
import mujoco.viewer

# Locked Tank & Propellant Constants:
# - Twin Longitudinal: 2x [Ø130mm x 600mm] (6.45L each) @ 3,000 PSI -> 20 Bar (1,385g x 2 = 2,770g usable)
# - Horizontal Rear:   1x [Ø115mm x 282mm] (2.00L)      @ 4,500 PSI -> 20 Bar (570g usable; 616g total)
TANK_INIT = 1.385                 # kg usable N2 per main 6.45L tank
AUX_TANK_INIT = 0.570             # kg usable N2 in horizontal 2.00L 4,500 PSI tank
DRY_MASS_KG = 12.150              # 10.800kg base + 1.350kg 2L 4,500 PSI bottle & regulator hardware
HEEL_N2_KG = 0.342                # 296g (main) + 46g (2L aux) residual N2 at 20 Bar cutoff
CUTOFF_MASS_KG = DRY_MASS_KG + HEEL_N2_KG   # 12.492 kg
USABLE_N2_KG = (2.0 * TANK_INIT) + AUX_TANK_INIT  # 3.340 kg (3,340 g)
WET_MASS_KG = CUTOFF_MASS_KG + USABLE_N2_KG       # 15.832 kg
USABLE_N2_G = USABLE_N2_KG * 1000.0               # 3,340.0 g

MDOT_CORNER = 0.0958              # kg/s per 50.8N corner thruster @ 290 psig
MDOT_MAIN = 0.710                 # kg/s for 502N rear main thruster @ 1,750 PSI

# Static feed-forward trim for X_com = -0.025m (front arm 0.435m vs rear arm 0.385m)
TRIM_FRONT = 0.385 / 0.435        # 0.8851
TRIM_REAR = 1.000
MAX_LEVEL_THRUST = 2.0 * 50.80 * (TRIM_FRONT + TRIM_REAR)  # 191.52 N

MODES = {
    1: "VERTICAL HOP & HOVER",
    2: "360 BARREL ROLL",
    3: "360 BACKFLIP",
    4: "MANIC 3.23g ROCKET PUNCH",
    5: "SKATEBOARD KICKFLIP",
    6: "180 HOP-TURN & LOWRIDER DANCE",
}


def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_to_euler(q):
    w, x, y, z = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def make_bar(frac, width=14):
    f = clamp(frac, 0.0, 1.0)
    filled = int(round(f * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


class StuntGNC:
    def __init__(self, m, d):
        self.m = m
        self.d = d
        self.mode_id = 1
        self.run_idx = 0
        self.phase = "PAD IDLE"
        self.last_phase = None
        self.last_telem_tick = -1
        self.t_mode = 0.0
        self.int_roll = 0.0
        self.pid_int = [0.0, 0.0, 0.0]
        self.flip_t0 = None
        self.landed = False
        self.airborne = False
        self.airborne = False
        self.int_pitch = 0.0
        self.int_yaw = 0.0
        self.yaw_ref = 0.0
        self.landed_t = None
        self.max_spd_kmh = 0.0
        self.peak_g = 1.0
        self.curr_g = 1.0
        self.prev_v = np.zeros(3)
        self.pending_cmd = None
        self.plume_ids = {
            "core": m.geom("plume_core").id,
            "mist": m.geom("plume_mist").id,
            "fl": m.geom("plume_fl").id,
            "fr": m.geom("plume_fr").id,
            "rl": m.geom("plume_rl").id,
            "rr": m.geom("plume_rr").id,
        }
        self.reset_vehicle(mode_id=1, full_refill=True)

    def queue_mode(self, mode_id):
        self.pending_cmd = ("mode", mode_id)

    def queue_refill(self):
        self.pending_cmd = ("refill", None)

    def process_pending(self):
        cmd = self.pending_cmd
        if cmd is None:
            return False
        self.pending_cmd = None
        kind, val = cmd
        if kind == "mode":
            self.reset_vehicle(mode_id=val, full_refill=True)
        elif kind == "refill":
            self.reset_vehicle(mode_id=self.mode_id, full_refill=True)
        return True

    def reset_vehicle(self, mode_id=None, full_refill=False):
        if mode_id is not None:
            self.mode_id = mode_id
        mujoco.mj_resetData(self.m, self.d)
        if full_refill or self.m.body_mass[1] <= CUTOFF_MASS_KG + 0.05:
            self.m.body_mass[1] = WET_MASS_KG
        mujoco.mj_forward(self.m, self.d)

        self.run_idx += 1
        self.t_mode = 0.0
        self.int_roll = 0.0
        self.int_pitch = 0.0
        self.int_yaw = 0.0
        _, _, y = quat_to_euler(self.d.qpos[3:7])
        self.yaw_ref = y
        self.landed_t = None
        self.max_spd_kmh = 0.0
        self.peak_g = 1.0
        self.curr_g = 1.0
        self.prev_v = np.zeros(3)
        self.last_phase = None
        self.last_telem_tick = -1
        self._print_banner()

    def _print_banner(self):
        n2_g = max(0.0, (self.m.body_mass[1] - CUTOFF_MASS_KG) * 1000.0)
        print()
        print("=" * 120)
        print(
            f"  RUN #{self.run_idx:<2d} | MODE [{self.mode_id}]: {MODES[self.mode_id]:<30s} | "
            f"TANKS: 2x6.45L@3000psi + 1x2.00L@4500psi (14.90L) | N2: {n2_g:6.1f}g"
        )
        print("  KEYS   | [1] Hop/Hover  [2] Barrel Roll  [3] Backflip  [4] 3.23g Rocket Punch  [5] Kickflip  [6] 180+Lowrider  [0]/[R] Refill")
        print("-" * 120)
        print("  TIME   | ALT (Z)   VEL (Vz)   SPD   | ROLL     PITCH    YAW    | THRUST [FL, FR, RL, RR | MAIN] | SUSP   | N2 LEFT")
        print("=" * 120)

    def _euler(self):
        qw, qx, qy, qz = self.d.qpos[3:7]
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        sinp = 2.0 * (qw * qy - qz * qx)
        pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return roll, pitch, yaw

    def _quat_mul(self, q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return (
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
        )

    def _euler_to_quat(self, roll, pitch, yaw):
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        return (
            cr*cp*cy + sr*sp*sy,
            sr*cp*cy - cr*sp*sy,
            cr*sp*cy + sr*cp*sy,
            cr*cp*sy - sr*sp*cy,
        )

    def _pid_attitude(
        self, u_base, roll_des, pitch_des, yaw_des,
        kp=(3.2, 3.6, 2.4), ki=(0.4, 0.4, 0.2), kd=(0.85, 0.95, 0.65),
        wx_des=0.0, wy_des=0.0, wz_des=0.0,
        err_override=None, yaw_cap=0.65, collective_prio=True
    ):
        q = tuple(self.d.qpos[3:7])
        q_des = self._euler_to_quat(roll_des, pitch_des, yaw_des)
        q_des_inv = (q_des[0], -q_des[1], -q_des[2], -q_des[3])
        qw, qx, qy, qz = self._quat_mul(q_des_inv, q)
        if qw < 0.0:
            qx, qy, qz = -qx, -qy, -qz

        ex, ey, ez = 2.0 * qx, 2.0 * qy, 2.0 * qz
        if err_override is not None:
            if err_override[0] is not None:
                ex = err_override[0]
            if err_override[1] is not None:
                ey = err_override[1]
            if err_override[2] is not None:
                ez = err_override[2]

        dt = self.m.opt.timestep
        if not hasattr(self, "pid_int"):
            self.pid_int = [0.0, 0.0, 0.0]
        self.pid_int[0] = clamp(self.pid_int[0] + ex * dt, -0.4, 0.4)
        self.pid_int[1] = clamp(self.pid_int[1] + ey * dt, -0.4, 0.4)
        self.pid_int[2] = clamp(self.pid_int[2] + ez * dt, -0.4, 0.4)

        wx, wy, wz = self.d.qvel[3:6]
        desat = max(0.28, 1.0 - max(0.0, u_base - 0.72) * 2.4) if collective_prio else 1.0

        u_r = clamp(-kp[0]*ex - ki[0]*self.pid_int[0] - kd[0]*(wx - wx_des), -1.0, 1.0) * desat
        u_p = clamp(-kp[1]*ey - ki[1]*self.pid_int[1] - kd[1]*(wy - wy_des), -1.0, 1.0) * desat
        u_y = clamp(-kp[2]*ez - ki[2]*self.pid_int[2] - kd[2]*(wz - wz_des), -yaw_cap, yaw_cap) * desat

        return [
            clamp(u_base + u_r - u_p - u_y),
            clamp(u_base - u_r - u_p + u_y),
            clamp(u_base + u_r + u_p + u_y),
            clamp(u_base - u_r + u_p - u_y),
        ]

    def _retro_throttle(self, z, vz, u_hover):
        g = 9.81
        h_agl = max(0.0, z - 0.125)
        vz_td = -0.22
        if vz >= vz_td and h_agl > 0.20:
            return 0.0

        # Available upward net deceleration at 88% collective (leaving 12% for PID attitude)
        a_brake = max(1.2, g * (0.88 / max(u_hover, 0.35) - 1.0))
        h_ign = max(0.35, (vz * vz - vz_td * vz_td) / (2.0 * a_brake) + 0.18)

        if h_agl > h_ign and vz > -1.2:
            return 0.0

        # Parabolic velocity reference down to -0.22 m/s at touchdown
        vz_ref = -math.sqrt(vz_td * vz_td + 2.0 * a_brake * max(h_agl - 0.01, 0.0))
        if h_agl < 0.35:
            vz_ref = max(vz_ref, -1.5 * h_agl + vz_td)

        a_req = max(0.0, (vz * vz - vz_td * vz_td) / (2.0 * max(h_agl, 0.06)))
        u_ff = u_hover * (1.0 + a_req / g)
        u_fb = 0.45 * (vz_ref - vz)
        return clamp(u_ff + u_fb, 0.0, 0.94)

    def _is_upright_touchdown(self, z, roll, pitch):
        return (z <= 0.128) and (abs(roll) < math.radians(35.0)) and (abs(pitch) < math.radians(35.0))

    def set_mode(self, mode):
        self.pending_mode = int(mode)

    def on_key(self, keycode):
        now = time.monotonic()
        if keycode == getattr(self, '_last_key', None) and (now - getattr(self, '_last_key_t', 0.0)) < 0.25:
            return
        self._last_key = keycode
        self._last_key_t = now
        if 49 <= keycode <= 54:
            self.set_mode(keycode - 48)
        elif 321 <= keycode <= 326:
            self.set_mode(keycode - 320)
        elif keycode in (48, 320, 82, 114):
            self.set_mode(getattr(self, 'mode_id', 1))

    def _apply_pending_mode(self):
        target = getattr(self, 'pending_mode', None)
        if target is None:
            return
        self.pending_mode = None
        if hasattr(self, 'reset'):
            self.reset()
        else:
            mujoco.mj_resetData(self.m, self.d)
            mujoco.mj_forward(self.m, self.d)
        if hasattr(self, 'refill'):
            self.refill()
        pass
        self.bingo = False
        self.mode_id = target
        if not callable(getattr(self, 'mode', None)):
            self.mode = target
        self.t_mode = 0.0
        self.int_roll = 0.0
        self.int_pitch = 0.0
        self.pid_int = [0.0, 0.0, 0.0]
        self.flip_t0 = None
        self.airborne = False
        self.landed = False
        self.phase = 'PAD ARMED'
        self.run_num = getattr(self, 'run_num', 1) + 1
        names = {
            1: 'VERTICAL HOP & HOVER',
            2: '360 BARREL ROLL',
            3: '360 BACKFLIP',
            4: 'MANIC 3.23g ROCKET PUNCH',
            5: 'SKATEBOARD KICKFLIP',
            6: '180 + LOWRIDER',
        }
        print('\n' + '=' * 120)
        print(f'  RUN #{self.run_num}  | MODE [{target}]: {names.get(target, "CUSTOM")} | N2 REFILLED (3340.0g)')
        print('=' * 120, flush=True)

    def step(self):
        self._apply_pending_mode()
        dt = self.m.opt.timestep
        self.t_mode += dt
        t = self.t_mode

        z = float(self.d.qpos[2])
        vx, vy, vz = float(self.d.qvel[0]), float(self.d.qvel[1]), float(self.d.qvel[2])
        v_now = np.array([vx, vy, vz])
        acc = (v_now - self.prev_v) / dt
        self.prev_v = v_now
        self.curr_g = math.hypot(acc[0], acc[1], acc[2] + 9.81) / 9.81
        spd_kmh = math.hypot(vx, vy) * 3.6
        if spd_kmh > self.max_spd_kmh:
            self.max_spd_kmh = spd_kmh
        if self.curr_g > self.peak_g and t > 0.05:
            self.peak_g = self.curr_g

        roll, pitch, yaw = quat_to_euler(self.d.qpos[3:7])
        wx, wy, wz = float(self.d.qvel[3]), float(self.d.qvel[4]), float(self.d.qvel[5])

        self.int_roll += wx * dt
        self.int_pitch += wy * dt
        self.int_yaw += wz * dt

        n2_kg = max(0.0, self.m.body_mass[1] - CUTOFF_MASS_KG)
        if n2_kg <= 0.0:
            self.d.ctrl[:] = 0.0
            self.phase = "BINGO N2 / FLAMEOUT"
            self._update_plumes()
            self._log_telemetry(z, vz, vx, vy, roll, pitch, yaw)
            return

        u4 = [0.0, 0.0, 0.0, 0.0]
        u_main = 0.0
        mass = self.m.body_mass[1]
        u_hover = (mass * 9.81) / MAX_LEVEL_THRUST

        # MODE [1]: VERTICAL HOP & HOVER (~2.50 m apex hover)
        g = abs(self.m.opt.gravity[2])
        if self.mode_id == 1:
            if t < 0.12:
                self.phase = "PAD ARMED"
                u4 = [0.0, 0.0, 0.0, 0.0]
            elif t < 1.65 and z < 2.15:
                self.phase = "BOOST / ASCENT"
                u4 = self._pid_attitude(0.95, 0.0, 0.0, self.yaw_ref)
            elif t < 2.95:
                self.phase = "APEX HOVER HOLD"
                u_h = clamp(u_hover + 1.35 * (2.35 - z) - 0.95 * vz)
                u4 = self._pid_attitude(u_h, 0.0, 0.0, self.yaw_ref)
            else:
                self.phase = "LCVx RETRO DESCENT"
                u_base = self._retro_throttle(z, vz, u_hover)
                u4 = self._pid_attitude(u_base, 0.0, 0.0, self.yaw_ref)

        elif self.mode_id == 2:
            if t < 0.12:
                self.phase = "PAD ARMED"
                u4 = [0.0, 0.0, 0.0, 0.0]
            elif self.flip_t0 is None and t < 1.75 and z < 2.25:
                self.phase = "BOOST / ASCENT"
                u4 = self._pid_attitude(0.98, 0.0, 0.0, self.yaw_ref)
            else:
                if self.flip_t0 is None:
                    self.flip_t0 = t
                tau = clamp((t - self.flip_t0) / 1.05, 0.0, 1.0)
                r_des = 2.0 * math.pi * 0.5 * (1.0 - math.cos(math.pi * tau))
                wx_des = 2.0 * math.pi * 0.5 * (math.pi / 1.05) * math.sin(math.pi * tau)
                if tau < 1.0:
                    self.phase = "360 BARREL ROLL (PID)"
                    u4 = self._pid_attitude(
                        0.52, r_des, 0.0, self.yaw_ref,
                        kp=(4.4, 3.6, 2.2), ki=(0.2, 0.2, 0.1), kd=(1.15, 0.95, 0.65),
                        wx_des=wx_des, err_override=(self.int_roll - r_des, None, None),
                        yaw_cap=0.25, collective_prio=False,
                    )
                else:
                    self.phase = "ROLL SETTLE & RETRO"
                    u_base = self._retro_throttle(z, vz, u_hover) if (z < 2.3 and vz < -0.4) else 0.18
                    u4 = self._pid_attitude(
                        u_base, 0.0, 0.0, self.yaw_ref,
                        kp=(4.2, 3.6, 2.4), kd=(1.25, 0.95, 0.65),
                        err_override=(self.int_roll - 2.0 * math.pi, None, None),
                        collective_prio=(z < 1.4 and vz < -1.0),
                    )

        elif self.mode_id == 3:
            if t < 0.12:
                self.phase = "PAD ARMED"
                u4 = [0.0, 0.0, 0.0, 0.0]
            elif self.flip_t0 is None and t < 1.75 and z < 2.30:
                self.phase = "HIGH BOOST / ASCENT"
                u4 = self._pid_attitude(0.98, 0.0, 0.0, self.yaw_ref)
            else:
                if self.flip_t0 is None:
                    self.flip_t0 = t
                tau = clamp((t - self.flip_t0) / 1.05, 0.0, 1.0)
                p_des = -2.0 * math.pi * 0.5 * (1.0 - math.cos(math.pi * tau))
                wy_des = -2.0 * math.pi * 0.5 * (math.pi / 1.05) * math.sin(math.pi * tau)
                if tau < 1.0:
                    self.phase = "360 BACKFLIP (PID)"
                    u4 = self._pid_attitude(
                        0.52, 0.0, p_des, self.yaw_ref,
                        kp=(3.6, 4.6, 2.2), ki=(0.2, 0.2, 0.1), kd=(0.95, 1.20, 0.65),
                        wy_des=wy_des, err_override=(None, self.int_pitch - p_des, None),
                        yaw_cap=0.25, collective_prio=False,
                    )
                else:
                    self.phase = "BACKFLIP SETTLE & RETRO"
                    u_base = self._retro_throttle(z, vz, u_hover) if (z < 2.4 and vz < -0.4) else 0.18
                    u4 = self._pid_attitude(
                        u_base, 0.0, 0.0, self.yaw_ref,
                        kp=(3.6, 4.4, 2.4), kd=(0.95, 1.25, 0.65),
                        err_override=(None, self.int_pitch + 2.0 * math.pi, None),
                        collective_prio=(z < 1.4 and vz < -1.0),
                    )

        elif self.mode_id == 4:
            if t < 0.12:
                self.phase = "LAUNCH TRIM"
                u4 = self._pid_attitude(0.42, 0.0, 0.0, self.yaw_ref)
            elif t < 0.97:
                self.phase = "3.23g ROCKET PUNCH!"
                u_main = 1.0
                u4 = self._pid_attitude(0.40, 0.0, 0.0, self.yaw_ref, kp=(3.4, 4.2, 2.6))
            else:
                self.phase = "COAST & WHEEL BRAKE"
                u_main = 0.0
                u4 = [0.0, 0.0, 0.0, 0.0]
                self.d.ctrl[5:9] = 0.0

        elif self.mode_id == 5:
            if t < 0.12:
                self.phase = "OLLIE CROUCH"
                u4 = [0.0, 0.0, 0.0, 0.0]
            elif self.flip_t0 is None and t < 1.70 and z < 2.20:
                self.phase = "OLLIE POP (+15deg NOSE)"
                u4 = self._pid_attitude(0.96, 0.0, math.radians(-15.0), self.yaw_ref)
            else:
                if self.flip_t0 is None:
                    self.flip_t0 = t
                tau = clamp((t - self.flip_t0) / 1.05, 0.0, 1.0)
                r_des = 2.0 * math.pi * 0.5 * (1.0 - math.cos(math.pi * tau))
                wx_des = 2.0 * math.pi * 0.5 * (math.pi / 1.05) * math.sin(math.pi * tau)
                pitch_hold = math.radians(-15.0) * (1.0 - tau)
                if tau < 1.0:
                    self.phase = "KICKFLIP (SINGLE PID)"
                    u4 = self._pid_attitude(
                        0.52, r_des, pitch_hold, self.yaw_ref,
                        kp=(4.4, 3.6, 2.2), ki=(0.2, 0.2, 0.1), kd=(1.15, 0.95, 0.65),
                        wx_des=wx_des, err_override=(self.int_roll - r_des, None, None),
                        yaw_cap=0.25, collective_prio=False,
                    )
                else:
                    self.phase = "KICKFLIP CATCH & RETRO"
                    u_base = self._retro_throttle(z, vz, u_hover) if (z < 2.3 and vz < -0.4) else 0.18
                    u4 = self._pid_attitude(
                        u_base, 0.0, 0.0, self.yaw_ref,
                        kp=(4.2, 3.6, 2.4), kd=(1.25, 0.95, 0.65),
                        err_override=(self.int_roll - 2.0 * math.pi, None, None),
                        collective_prio=(z < 1.4 and vz < -1.0),
                    )
        if z > 0.28:
            self.airborne = True
        if z > 0.28:
            self.airborne = True
        if self.mode_id in (1, 2, 3, 5) and getattr(self, 'airborne', False) and (self.flip_t0 is None or (t - self.flip_t0) >= 1.0):
            if getattr(self, 'landed', False) or (z < 0.138 and abs(vz) < 0.32):
                self.landed = True
                self.phase = "TOUCHDOWN / SETTLED"
                self.pid_int = [0.0, 0.0, 0.0]
                u4 = [0.0, 0.0, 0.0, 0.0]
        # MODE [6]: 180 HOP-TURN (Accelerate yaw 0->88 deg, priority-desaturated brake 88->180 deg) & LOWRIDER DANCE
        elif self.mode_id == 6:
            yaw_goal = wrap_pi(self.yaw_ref + math.pi)
            if t < 0.15:
                self.phase = "PAD ARMED"
            elif t < 1.60 and z < 1.95:
                self.phase = "HOP POP"
                u4 = self._pid_attitude(1.0, 0.0, 0.0, self.yaw_ref)
            elif self.int_yaw < math.radians(88.0) and z > 0.45 and self.landed_t is None:
                self.phase = "180 MID-AIR YAW TURN"
                u_roll = -0.55 * wx
                u_pitch = -0.60 * wy
                u4 = [
                    clamp(0.02 + u_roll - u_pitch),
                    clamp(0.98 - u_roll - u_pitch),
                    clamp(0.98 + u_roll + u_pitch),
                    clamp(0.02 - u_roll + u_pitch),
                ]
            elif not self._is_upright_touchdown(z, roll, pitch) and self.landed_t is None:
                self.phase = "180 LOCK & SETTLE"
                u_ret = self._retro_throttle(z, vz, u_hover)
                # Keep 0.30 mid-throttle bias & cap yaw authority at 0.45 so pitch & roll never saturate
                u_base = max(u_ret, 0.30 if (abs(wz) > 0.35 or abs(wrap_pi(yaw - yaw_goal)) > 0.08) else 0.0)
                u4 = self._pid_attitude(
                    u_base, 0.0, 0.0, yaw_goal,
                    kp_r=3.4, kd_r=0.80, kp_p=4.0, kd_p=0.90, kp_y=2.6, kd_y=0.95, yaw_cap=0.45,
                )
            else:
                if self.landed_t is None:
                    self.landed_t = t
                dt_dance = t - self.landed_t
                if dt_dance < 0.45:
                    self.phase = "LOWRIDER: FRONT POP"
                    u4 = [0.96, 0.96, 0.0, 0.0]
                elif dt_dance < 0.90:
                    self.phase = "LOWRIDER: REAR POP"
                    u4 = [0.0, 0.0, 0.96, 0.96]
                elif dt_dance < 1.35:
                    self.phase = "LOWRIDER: 3-WHEEL LEFT"
                    u4 = [0.92, 0.0, 0.92, 0.0]
                elif dt_dance < 1.80:
                    self.phase = "LOWRIDER: 3-WHEEL RIGHT"
                    u4 = [0.0, 0.92, 0.0, 0.92]
                elif dt_dance < 2.25:
                    self.phase = "LOWRIDER: ALL-4 HOP"
                    u4 = self._pid_attitude(0.95, 0.0, 0.0, yaw_goal)
                else:
                    self.phase = "DANCE COMPLETE / SETTLED"
                    u4 = [0.0, 0.0, 0.0, 0.0]

        self.d.ctrl[0] = u4[0]
        self.d.ctrl[1] = u4[1]
        self.d.ctrl[2] = u4[2]
        self.d.ctrl[3] = u4[3]
        self.d.ctrl[4] = u_main

        mdot = MDOT_CORNER * sum(u4) + MDOT_MAIN * u_main
        if mdot > 0.0:
            self.m.body_mass[1] = max(CUTOFF_MASS_KG, self.m.body_mass[1] - mdot * dt)

        self._update_plumes()
        self._log_telemetry(z, vz, vx, vy, roll, pitch, yaw)

    def _update_plumes(self):
        u_fl, u_fr, u_rl, u_rr, u_main = [float(x) for x in self.d.ctrl[:5]]
        self.m.geom_rgba[self.plume_ids["core"]][3] = 0.85 * u_main
        self.m.geom_rgba[self.plume_ids["mist"]][3] = 0.42 * u_main
        self.m.geom_rgba[self.plume_ids["fl"]][3] = 0.35 * u_fl
        self.m.geom_rgba[self.plume_ids["fr"]][3] = 0.35 * u_fr
        self.m.geom_rgba[self.plume_ids["rl"]][3] = 0.35 * u_rl
        self.m.geom_rgba[self.plume_ids["rr"]][3] = 0.35 * u_rr

    def update_hud(self, viewer):
        if not hasattr(viewer, "set_texts"):
            return
        z = float(self.d.qpos[2])
        vx, vy, vz = float(self.d.qvel[0]), float(self.d.qvel[1]), float(self.d.qvel[2])
        spd_ms = math.hypot(vx, vy)
        spd_kmh = spd_ms * 3.6
        roll, pitch, yaw = quat_to_euler(self.d.qpos[3:7])
        susp_mm = max(self.d.qpos[7], self.d.qpos[9], self.d.qpos[11], self.d.qpos[13]) * 1000.0
        n2_g = max(0.0, (self.m.body_mass[1] - CUTOFF_MASS_KG) * 1000.0)
        n2_frac = n2_g / USABLE_N2_G
        u = [float(x) for x in self.d.ctrl[:5]]

        font = mujoco.mjtFontScale.mjFONTSCALE_100
        gp = mujoco.mjtGridPos

        tl_k = "MODE\nPHASE\nTIME\nALT (Z)\nVERT VEL\nROLL / PITCH\nYAW / SUSP"
        tl_v = (
            f"[{self.mode_id}] {MODES[self.mode_id]}\n"
            f"{self.phase}\n"
            f"{self.t_mode:5.2f} s\n"
            f"{z:5.2f} m\n"
            f"{vz:+5.2f} m/s\n"
            f"{math.degrees(roll):+6.1f} / {math.degrees(pitch):+6.1f} deg\n"
            f"{math.degrees(yaw):+6.1f} deg / {susp_mm:4.1f} mm"
        )

        tr_k = "TANKS (14.9L)\nUSABLE N2\nFL THRUSTER\nFR THRUSTER\nRL THRUSTER\nRR THRUSTER\nMAIN 502N"
        tr_v = (
            f"2x6.45L + 2.0L\n"
            f"{make_bar(n2_frac, 12)} {n2_g:6.0f}g ({n2_frac*100:3.0f}%)\n"
            f"{make_bar(u[0], 10)} {u[0]*100:3.0f}%\n"
            f"{make_bar(u[1], 10)} {u[1]*100:3.0f}%\n"
            f"{make_bar(u[2], 10)} {u[2]*100:3.0f}%\n"
            f"{make_bar(u[3], 10)} {u[3]*100:3.0f}%\n"
            f"{make_bar(u[4], 10)} {u[4]*100:3.0f}%"
        )

        br_k = "SPEEDOMETER\nGROUND SPD\nSPEED BAR\nPEAK SPEED\nG-LOAD / MAX"
        br_v = (
            f"{spd_kmh:6.1f} km/h\n"
            f"{spd_ms:6.2f} m/s\n"
            f"{make_bar(spd_kmh / 120.0, 14)}\n"
            f"{self.max_spd_kmh:6.1f} km/h\n"
            f"{self.curr_g:4.2f}g / {self.peak_g:4.2f}g"
        )

        bl_k = "STUNT KEYS\nPARTY KEYS\nREFILL"
        bl_v = (
            "[1] Hop  [2] Barrel Roll  [3] Backflip\n"
            "[4] Rocket Punch  [5] Kickflip  [6] 180+Lowrider\n"
            "[0] or [R] Refill N2 to 3,340g"
        )

        viewer.set_texts([
            (font, gp.mjGRID_TOPLEFT, tl_k, tl_v),
            (font, gp.mjGRID_TOPRIGHT, tr_k, tr_v),
            (font, gp.mjGRID_BOTTOMRIGHT, br_k, br_v),
            (font, gp.mjGRID_BOTTOMLEFT, bl_k, bl_v),
        ])

    def _log_telemetry(self, z, vz, vx, vy, roll, pitch, yaw):
        active = (z > 0.165) or (sum(self.d.ctrl[:5]) > 0.01) or ("LOWRIDER" in self.phase)
        tick = int(self.t_mode * (10 if active else 1))
        if tick == self.last_telem_tick and self.phase == self.last_phase:
            return
        self.last_telem_tick = tick

        if self.phase != self.last_phase:
            self.last_phase = self.phase
            bar = f"--- [ MODE {self.mode_id} >> {self.phase} ] "
            print(bar + "-" * max(4, 120 - len(bar)))

        spd_kmh = math.hypot(vx, vy) * 3.6
        susp_mm = max(self.d.qpos[7], self.d.qpos[9], self.d.qpos[11], self.d.qpos[13]) * 1000.0
        n2_g = max(0.0, (self.m.body_mass[1] - CUTOFF_MASS_KG) * 1000.0)
        n2_pct = min(100.0, (n2_g / USABLE_N2_G) * 100.0)
        u = self.d.ctrl[:5]
        print(
            f"  {self.t_mode:5.2f}s | {z:5.2f}m  {vz:+6.2f}m/s {spd_kmh:5.1f}kph | "
            f"{math.degrees(roll):+6.1f}° {math.degrees(pitch):+6.1f}° {math.degrees(yaw):+6.1f}° | "
            f"[{u[0]:.2f},{u[1]:.2f},{u[2]:.2f},{u[3]:.2f} | {u[4]:.2f}] | {susp_mm:4.1f}mm | {n2_g:6.1f}g ({n2_pct:3.0f}%)"
        )


def main():
    m = mujoco.MjModel.from_xml_path("roadster_1_5.xml")
    d = mujoco.MjData(m)
    gnc = StuntGNC(m, d)
    with mujoco.viewer.launch_passive(m, d, key_callback=gnc.on_key) as viewer:
        viewer.cam.distance = 6.5
        viewer.cam.elevation = -18.0
        viewer.cam.azimuth = 135.0
        while viewer.is_running():
            t0 = time.perf_counter()
            gnc.step()
            mujoco.mj_step(m, d)
            viewer.cam.lookat[:] = d.qpos[:3]
            viewer.sync()
            dt_rem = m.opt.timestep - (time.perf_counter() - t0)
            if dt_rem > 0:
                time.sleep(dt_rem)


if __name__ == "__main__":
    main()
