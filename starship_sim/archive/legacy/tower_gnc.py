import math
import mujoco
import numpy as np


class TowerGNC:
    """Modular Mechazilla Chopstick Tower GNC Controller (500 Hz)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        hover_target: np.ndarray,
        arm_open_angle: float = 0.70,
        arm_close_angle: float = 0.000,
        slot_lock_sec: float = 0.85,
        arm_close_sec: float = 1.20,
        dt: float = 0.002,
    ):
        self.model = model
        self.hover_target = hover_target.copy()
        self.arm_open_angle = arm_open_angle
        self.arm_close_angle = arm_close_angle
        self.slot_lock_sec = slot_lock_sec
        self.arm_close_sec = arm_close_sec
        self.dt = dt

        # Calibrate linear rail geometry at initialization
        d_cal = mujoco.MjData(model)
        gid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_left_rail")
        gid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_right_rail")
        q0_adr = int(model.jnt_qposadr[int(model.actuator_trnid[0, 0])])
        q1_adr = int(model.jnt_qposadr[int(model.actuator_trnid[1, 0])])

        d_cal.qpos[q0_adr] = 0.0
        d_cal.qpos[q1_adr] = 0.0
        mujoco.mj_forward(model, d_cal)
        self.yl0 = float(d_cal.geom_xpos[gid_l][1]) - float(model.geom_size[gid_l][1])
        self.yr0 = float(d_cal.geom_xpos[gid_r][1]) + float(model.geom_size[gid_r][1])

        d_cal.qpos[q0_adr] = 0.01
        mujoco.mj_forward(model, d_cal)
        self.dyl = ((float(d_cal.geom_xpos[gid_l][1]) - float(model.geom_size[gid_l][1])) - self.yl0) / 0.01

        d_cal.qpos[q0_adr] = 0.0
        d_cal.qpos[q1_adr] = 0.01
        mujoco.mj_forward(model, d_cal)
        self.dyr = ((float(d_cal.geom_xpos[gid_r][1]) + float(model.geom_size[gid_r][1])) - self.yr0) / 0.01

        self.reset()

    def reset(self) -> None:
        self.slot_lock_timer = 0.0
        self.arm_close_timer = 0.0
        self.arms_closing = False
        self.arm_angle = self.arm_open_angle
        self.locked_arm_ctrl: tuple[float, float] | None = None

    def step(
        self,
        data: mujoco.MjData,
        ep_idx: int,
        t: float,
        pin_nav: np.ndarray,
        vel_nav: np.ndarray,
        tilt_deg: float,
        engine_lit: bool,
        engine_cutoff: bool,
    ) -> tuple[bool, float]:
        err_z_m = abs(float(pin_nav[2]) - float(self.hover_target[2]))
        err_xy_m = float(np.linalg.norm(pin_nav[:2] - self.hover_target[:2]))
        speed_3d = float(np.linalg.norm(vel_nav))

        if not self.arms_closing and not engine_cutoff:
            in_catch_window = (
                engine_lit
                and float(pin_nav[2]) < float(self.hover_target[2]) + 0.95
                and err_xy_m < 0.34
                and tilt_deg < 5.0
                and speed_3d < 1.25
            )
            if engine_lit and err_xy_m < 0.080 and err_z_m < 0.095 and speed_3d < 0.25 and tilt_deg < 3.5:
                self.slot_lock_timer += self.dt
            else:
                self.slot_lock_timer = max(0.0, self.slot_lock_timer - 2.0 * self.dt)

            if in_catch_window or (self.slot_lock_timer >= self.slot_lock_sec):
                self.arms_closing = True
                print(
                    f"  >>> [TOWER GNC: CLOSING CHOPSTICKS] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"err_xy={err_xy_m * 100:.2f}cm | pin_z={pin_nav[2]:.3f}m"
                )

        if self.arms_closing:
            self.arm_close_timer += self.dt
            alpha_arm = float(np.clip(self.arm_close_timer / self.arm_close_sec, 0.0, 1.0))
            self.arm_angle = (1.0 - alpha_arm) * self.arm_open_angle + alpha_arm * self.arm_close_angle
        else:
            alpha_arm = 0.0
            self.arm_angle = self.arm_open_angle

        yl_open = self.yl0 + self.dyl * self.arm_open_angle
        yr_open = self.yr0 + self.dyr * (-self.arm_open_angle)
        yl_close = self.yl0 + self.dyl * self.arm_close_angle
        yr_close = self.yr0 + self.dyr * (-self.arm_close_angle)
        gap_open = 0.5 * (yl_open - yr_open)
        gap_close = max(0.180, 0.5 * (yl_close - yr_close))
        half_gap = (1.0 - alpha_arm) * gap_open + alpha_arm * gap_close

        if self.arms_closing and self.arm_close_timer >= 3.0:
            if self.locked_arm_ctrl is None:
                self.locked_arm_ctrl = (float(data.ctrl[0]), float(data.ctrl[1]))
                print(
                    f"  >>> [TOWER GNC: ARMS LOCKED] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"ctrl=({self.locked_arm_ctrl[0]:+.4f}, {self.locked_arm_ctrl[1]:+.4f})"
                )
            data.ctrl[0] = self.locked_arm_ctrl[0]
            data.ctrl[1] = self.locked_arm_ctrl[1]
        else:
            z_above = float(pin_nav[2]) - float(self.hover_target[2])
            if (engine_lit or self.arms_closing or engine_cutoff) and z_above < 3.2 and err_xy_m < 0.95:
                y_ship_pred = float(np.clip(float(pin_nav[1]) + 0.14 * float(vel_nav[1]), -0.14, 0.14))
                w_approach = 1.0 if (self.arms_closing or engine_cutoff) else float(np.clip((3.2 - z_above) / 1.8, 0.0, 1.0))
                w_center = float(np.clip(1.0 - max(0.0, alpha_arm - 0.92) / 0.08, 0.25, 1.0)) if engine_cutoff else 1.0
                y_track = w_approach * w_center * y_ship_pred
            else:
                y_track = 0.0

            data.ctrl[0] = float(((y_track + half_gap) - self.yl0) / self.dyl)
            data.ctrl[1] = float(((y_track - half_gap) - self.yr0) / self.dyr)

        return self.arms_closing, self.arm_angle

    def divert_open(self, data) -> tuple[bool, float]:
        self.arms_closing = False
        self.slot_dwell_timer = 0.0
        self.arm_close_timer = 0.0
        self.locked_arm_ctrl = None
        data.ctrl[0] = self.arm_open_angle
        data.ctrl[1] = -self.arm_open_angle
        return False, float(self.arm_open_angle)

