import mujoco
import numpy as np

# ============================================================================
# Mechazilla Tower & Chopstick Constants
# ============================================================================
HOVER_TARGET = np.array([0.0, 0.0, 4.0590])   # Catch-pin target cleanly above closed rails (m)
CORRIDOR_RADIUS = 0.092                       # 9.2 cm radial capture corridor
DIVERT_PAD_XY = np.array([12.0, 0.0])         # Safe contingency pad downrange of tower (m)
DIVERT_PAD_RADIUS = 2.50                      # 2.5 m safe contingency touchdown radius (m)

ARM_OPEN_ANGLE = 0.70                         # Chopsticks wide open (+40.1 / -40.1 deg)
ARM_CLOSE_ANGLE = 0.000                       # Parallel closed rails (0.0 deg -> zero +X gap widening)
SLOT_LOCK_SEC = 0.85                          # Stable slot dwell before commanding arm closure
ARM_CLOSE_SEC = 1.20                          # Chopstick sweep duration from open to closed (s)


class MechazillaTowerController:
    """Live airborne target-tracking Mechazilla tower and dynamic chopstick controller.

    Uses differential and common-mode control across the two chopstick arms:
      1. ACQUIRE_TRACK  : Continuously slews arm centerline in Y to track the falling ship.
      2. FUNNEL_APPROACH: Dynamically narrows/widens capture gap in real time based on
                          live altitude, crossrange error, and horizontal velocity.
      3. TERMINAL_CLAMP : Closes rails onto catch pins with velocity-lead compensation.
      4. CENTER_AND_LOCK: Walks captured booster to tower centerline (Y=0) and locks brakes.
      5. ABORT_RETRACT  : Flings arms wide open and clears airspace on range-safety abort.
    """

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.rail_geoms = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_left_rail"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_right_rail"),
        }

        # Calibrate linear mapping between joint angles and inner rail Y-edges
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

        yl_open = self.yl0 + self.dyl * ARM_OPEN_ANGLE
        yr_open = self.yr0 + self.dyr * (-ARM_OPEN_ANGLE)
        yl_close = self.yl0 + self.dyl * ARM_CLOSE_ANGLE
        yr_close = self.yr0 + self.dyr * (-ARM_CLOSE_ANGLE)

        self.gap_open = 0.5 * (yl_open - yr_open)
        self.gap_close = max(0.180, 0.5 * (yl_close - yr_close))
        self.reset()

    def reset(self) -> None:
        self.slot_lock_timer = 0.0
        self.arm_close_timer = 0.0
        self.arms_closing = False
        self.arms_locked = False
        self.locked_arm_ctrl: tuple[float, float] | None = None
        self.y_track_filt = 0.0
        self.gap_filt = self.gap_open
        self.mode = "ACQUIRE_TRACK"
        self._announced_funnel = False
        self._announced_abort_retract = False

    def set_open_initial(self, data: mujoco.MjData) -> None:
        data.qpos[0:2] = [ARM_OPEN_ANGLE, -ARM_OPEN_ANGLE]
        data.ctrl[0:2] = [ARM_OPEN_ANGLE, -ARM_OPEN_ANGLE]

    def set_parked(self, data: mujoco.MjData) -> None:
        data.qpos[0:2] = [ARM_CLOSE_ANGLE, -ARM_CLOSE_ANGLE]
        data.ctrl[0:2] = [ARM_CLOSE_ANGLE, -ARM_CLOSE_ANGLE]
        self.arms_locked = True
        self.mode = "PARKED"

    def _apply_arm_geometry(self, data: mujoco.MjData, y_center: float, half_gap: float) -> None:
        u0 = float(((y_center + half_gap) - self.yl0) / self.dyl)
        u1 = float(((y_center - half_gap) - self.yr0) / self.dyr)
        # Keep commands strictly within actuator control limits if defined
        if self.model.actuator_ctrllimited[0]:
            lo0, hi0 = self.model.actuator_ctrlrange[0]
            u0 = float(np.clip(u0, lo0, hi0))
        if self.model.actuator_ctrllimited[1]:
            lo1, hi1 = self.model.actuator_ctrlrange[1]
            u1 = float(np.clip(u1, lo1, hi1))
        data.ctrl[0] = u0
        data.ctrl[1] = u1

    def step(
        self,
        data: mujoco.MjData,
        dt: float,
        t: float,
        ep_idx: int,
        pin_nav: np.ndarray,
        vel_nav: np.ndarray,
        tilt_deg: float,
        engine_lit: bool,
        engine_cutoff: bool,
        abort_mode: str = "NONE",
    ) -> dict:
        err_z_m = abs(float(pin_nav[2]) - float(HOVER_TARGET[2]))
        err_xy_m = float(np.linalg.norm(pin_nav[:2] - HOVER_TARGET[:2]))
        speed_3d = float(np.linalg.norm(vel_nav))
        v_xy_mag = float(np.linalg.norm(vel_nav[:2]))
        z_above = float(pin_nav[2]) - float(HOVER_TARGET[2])

        # 1. Range-Safety Abort Retraction: immediately clear chopsticks out of the way
        if abort_mode != "NONE":
            self.arms_closing = False
            self.slot_lock_timer = 0.0
            self.mode = "ABORT_RETRACT"
            self.y_track_filt += min(1.0, 6.0 * dt) * (0.0 - self.y_track_filt)
            self.gap_filt += min(1.0, 8.0 * dt) * (self.gap_open - self.gap_filt)
            self._apply_arm_geometry(data, self.y_track_filt, self.gap_filt)
            if not self._announced_abort_retract:
                self._announced_abort_retract = True
                print(f"  >>> [TOWER ABORT RETRACT] Ep {ep_idx:02d} @ t={t:.2f}s | Opening chopsticks wide for divert clearance")
            return {
                "arms_closing": False,
                "arms_locked": False,
                "arm_angle": ARM_OPEN_ANGLE,
                "alpha_arm": 0.0,
                "mode": self.mode,
            }

        # 2. Check Terminal Capture Trigger
        if not self.arms_closing and not engine_cutoff:
            in_catch_window = (
                engine_lit
                and z_above < 0.95
                and err_xy_m < 0.34
                and tilt_deg < 5.0
                and speed_3d < 1.25
            )
            if engine_lit and err_xy_m < 0.080 and err_z_m < 0.095 and speed_3d < 0.25 and tilt_deg < 3.5:
                self.slot_lock_timer += dt
            else:
                self.slot_lock_timer = max(0.0, self.slot_lock_timer - 2.0 * dt)

            if in_catch_window or (self.slot_lock_timer >= SLOT_LOCK_SEC):
                self.arms_closing = True
                self.mode = "TERMINAL_CLAMP"
                print(
                    f"  >>> [CLOSING CHOPSTICKS] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"err_xy={err_xy_m * 100:.2f}cm | pin_z={pin_nav[2]:.3f}m"
                )

        # 3. Live Airborne Lateral Target Tracking (from drop release through terminal capture)
        if self.arms_closing and self.arm_close_timer >= 3.0:
            self.mode = "CENTER_AND_LOCK"
            if self.locked_arm_ctrl is None:
                self.locked_arm_ctrl = (float(data.ctrl[0]), float(data.ctrl[1]))
                self.arms_locked = True
                print(
                    f"  >>> [ARMS LOCKED] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"ctrl=({self.locked_arm_ctrl[0]:+.4f}, {self.locked_arm_ctrl[1]:+.4f})"
                )
            data.ctrl[0] = self.locked_arm_ctrl[0]
            data.ctrl[1] = self.locked_arm_ctrl[1]
            return {
                "arms_closing": True,
                "arms_locked": True,
                "arm_angle": ARM_CLOSE_ANGLE,
                "alpha_arm": 1.0,
                "mode": self.mode,
            }

        # Predictive velocity-lead lateral intercept point
        lead_tau = 0.14 if (engine_lit or self.arms_closing) else 0.22
        y_pred_raw = float(pin_nav[1]) + lead_tau * float(vel_nav[1])

        if engine_cutoff:
            # Gently center captured booster onto tower centerline (Y = 0) before locking
            self.mode = "CENTER_AND_LOCK"
            alpha_arm = 1.0
            w_center = float(np.clip(1.0 - max(0.0, self.arm_close_timer - 1.2) / 1.6, 0.0, 1.0))
            y_target = w_center * float(np.clip(y_pred_raw, -0.14, 0.14))
            gap_target = self.gap_close
            track_bw = 4.5
        elif self.arms_closing:
            self.mode = "TERMINAL_CLAMP"
            self.arm_close_timer += dt
            alpha_arm = float(np.clip(self.arm_close_timer / ARM_CLOSE_SEC, 0.0, 1.0))
            y_target = float(np.clip(y_pred_raw, -0.15, 0.15))
            gap_target = (1.0 - alpha_arm) * self.gap_filt + alpha_arm * self.gap_close
            track_bw = 10.0
        else:
            alpha_arm = 0.0
            # Live airborne slewing: aim chopsticks toward ship throughout entire flight
            if z_above > 22.0:
                self.mode = "ACQUIRE_TRACK"
                # Broad slewing envelope while high so arms visibly track airborne approach
                y_target = float(np.clip(0.35 * y_pred_raw, -0.26, 0.26))
                gap_target = self.gap_open
                track_bw = 3.0
            else:
                self.mode = "FUNNEL_APPROACH"
                if not self._announced_funnel and engine_lit:
                    self._announced_funnel = True
                    print(
                        f"  >>> [TOWER LIVE FUNNEL] Ep {ep_idx:02d} @ t={t:.2f}s | "
                        f"pin_z={pin_nav[2]:.2f}m | err_xy={err_xy_m * 100:.1f}cm"
                    )
                # Smoothly transition from wide airborne slew to precision slot alignment
                prox_w = float(np.clip((22.0 - z_above) / 19.0, 0.0, 1.0))
                max_y_slew = 0.26 * (1.0 - prox_w) + 0.15 * prox_w
                gain_y = 0.35 * (1.0 - prox_w) + 1.00 * prox_w
                y_target = float(np.clip(gain_y * y_pred_raw, -max_y_slew, max_y_slew))

                # Real-time dynamic aperture: widens for high altitude / lateral dispersion, narrows as ship stabilizes
                alt_spread = 0.42 * float(np.clip(z_above / 18.0, 0.0, 1.0))
                disp_spread = 0.75 * float(np.clip(err_xy_m + 0.30 * v_xy_mag, 0.0, 0.65))
                gap_target = float(np.clip(self.gap_close + 0.14 + alt_spread + disp_spread, self.gap_close + 0.12, self.gap_open))
                track_bw = 6.5

        if self.arms_closing and not engine_cutoff:
            pass
        elif engine_cutoff:
            self.arm_close_timer += dt

        self.y_track_filt += min(1.0, track_bw * dt) * (y_target - self.y_track_filt)
        self.gap_filt += min(1.0, 8.0 * dt) * (gap_target - self.gap_filt)
        self._apply_arm_geometry(data, self.y_track_filt, self.gap_filt)

        arm_angle = (1.0 - alpha_arm) * ARM_OPEN_ANGLE + alpha_arm * ARM_CLOSE_ANGLE
        return {
            "arms_closing": self.arms_closing,
            "arms_locked": self.arms_locked,
            "arm_angle": arm_angle,
            "alpha_arm": alpha_arm,
            "mode": self.mode,
        }

    def check_contacts(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ship_body_id: int,
        pin_post: np.ndarray,
        v_post: np.ndarray,
        true_err_xy_cm: float,
        true_tilt_deg: float,
        engine_cutoff: bool,
    ) -> tuple[bool, bool, str | None]:
        """Inspects MuJoCo contacts involving ship42.
        Returns (rail_contact, in_rail_catch_zone, fatal_collision_label_or_None).
        """
        rail_contact = False
        max_slot_tilt = 12.0 if engine_cutoff else 5.0
        in_capture_slot = (
            (self.arms_closing or engine_cutoff)
            and true_err_xy_cm <= CORRIDOR_RADIUS * 100.0
            and abs(float(pin_post[2]) - float(HOVER_TARGET[2])) < 0.45
            and true_tilt_deg < max_slot_tilt
        )

        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            g1, g2 = con.geom1, con.geom2
            b1 = model.geom_bodyid[g1]
            b2 = model.geom_bodyid[g2]
            if b1 != ship_body_id and b2 != ship_body_id:
                continue

            n1 = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or "").lower()
            n2 = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or "").lower()
            other_body = b2 if b1 == ship_body_id else b1
            other_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other_body) or "ground").lower()
            is_arm_body = ("chopstick" in other_name or "arm" in other_name or "arm" in n1 or "arm" in n2)
            is_rail = (
                g1 in self.rail_geoms
                or g2 in self.rail_geoms
                or "rail" in n1
                or "rail" in n2
                or (in_capture_slot and is_arm_body)
            )
            if is_rail:
                rail_contact = True
            else:
                label = "TOWER COLLISION" if ("tower" in other_name or is_arm_body) else "GROUND IMPACT"
                return rail_contact, False, label

        in_rail_catch_zone = (
            abs(float(pin_post[2]) - float(HOVER_TARGET[2])) < 0.095
            and true_err_xy_cm <= CORRIDOR_RADIUS * 100.0
            and abs(float(v_post[2])) < 0.45
        )
        return rail_contact, in_rail_catch_zone, None
