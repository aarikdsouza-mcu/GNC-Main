from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from models.vehicle import BoosterModel


class MiniMechazillaEnv:
    """6-DoF MuJoCo environment with chine/grid-fin aero, TVC, mass depletion, and plume visuals."""

    def __init__(
        self,
        xml_path: str | Path = "assets/scene.xml",
        vehicle_cfg_path: str | Path = "config/vehicle_params.yaml",
        mission_cfg_path: str | Path = "config/mission_profile.yaml",
    ):
        self.booster = BoosterModel(vehicle_cfg_path)
        with open(mission_cfg_path, "r", encoding="utf-8") as f:
            self.mission_cfg = yaml.safe_load(f)

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = self.mission_cfg["simulation"]["timestep_s"]

        self.booster_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "booster")
        self.root_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        self.qpos_adr = int(self.model.jnt_qposadr[self.root_jnt_id])
        self.dof_adr = int(self.model.jnt_dofadr[self.root_jnt_id])

        self.thrust_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "thrust_site")
        self.cop_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "aero_cop_site")
        self.fin_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gridfin_site")
        self.collar_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "collar_sensor")

        self.plume_core_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plume_core")
        self.plume_outer_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "plume_outer")
        self.plume_light_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_LIGHT, "plume_light")

        self.mass_kg = self.booster.m_wet
        self.arms_closed = False

    def reset(
        self,
        pos: np.ndarray | None = None,
        vel: np.ndarray | None = None,
        euler_deg: np.ndarray | list[float] | None = None,
    ) -> dict:
        mujoco.mj_resetData(self.model, self.data)

        init_cfg = self.mission_cfg["flight_phases"]["apogee_state"]
        p0 = np.asarray(init_cfg["position_m"] if pos is None else pos, dtype=float)
        v0 = np.asarray(init_cfg["velocity_mps"] if vel is None else vel, dtype=float)
        e_deg = init_cfg["euler_deg"] if euler_deg is None else euler_deg
        quat_xyzw = Rotation.from_euler("xyz", np.deg2rad(e_deg)).as_quat()
        quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])

        q0 = self.qpos_adr
        d0 = self.dof_adr
        self.data.qpos[q0 : q0 + 3] = p0
        self.data.qpos[q0 + 3 : q0 + 7] = quat_wxyz
        self.data.qvel[d0 : d0 + 3] = v0
        self.data.qvel[d0 + 3 : d0 + 6] = 0.0

        self.mass_kg = self.booster.m_wet
        self.arms_closed = False
        self._sync_mass_properties()
        self._update_plume_visuals(0.0, 0.0, 0.0)
        mujoco.mj_forward(self.model, self.data)
        return self.get_state()

    def _sync_mass_properties(self) -> None:
        props = self.booster.get_mass_properties(self.mass_kg)
        self.model.body_mass[self.booster_id] = props.mass_kg
        self.model.body_inertia[self.booster_id] = [
            props.ixx_kgm2,
            props.iyy_kgm2,
            props.izz_kgm2,
        ]
        self.model.body_ipos[self.booster_id, 2] = props.mujoco_ipos_z_m
        if self.cop_site_id >= 0:
            self.model.site_pos[self.cop_site_id, 2] = props.mujoco_ipos_z_m + 0.04

    def _update_plume_visuals(self, thrust_n: float, dx: float, dy: float) -> None:
        if self.plume_core_id < 0 or self.plume_outer_id < 0:
            return

        if thrust_n <= 0.0:
            self.model.geom_rgba[self.plume_core_id, 3] = 0.0
            self.model.geom_rgba[self.plume_outer_id, 3] = 0.0
            if self.plume_light_id >= 0:
                self.model.light_diffuse[self.plume_light_id] = [0.0, 0.0, 0.0]
            return

        throttle = float(np.clip(thrust_n / self.booster.t_max, 0.25, 1.0))
        flicker = 1.0 + 0.06 * np.sin(self.data.time * 145.0) + 0.03 * np.cos(self.data.time * 230.0)
        gimbal_pivot = np.array([0.0, 0.0, -0.68])

        z_nozzle = np.array([
            np.sin(dy),
            -np.sin(dx) * np.cos(dy),
            np.cos(dx) * np.cos(dy),
        ])
        q_xyzw = Rotation.from_euler("xy", [dx, dy]).as_quat()
        q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

        core_r = 0.038 + 0.016 * throttle
        outer_r = 0.064 + 0.026 * throttle
        core_half_len = (0.34 + 0.46 * throttle) * flicker
        outer_half_len = (0.58 + 0.86 * throttle) * flicker

        self.model.geom_size[self.plume_core_id] = [core_r, core_half_len, 0.0]
        self.model.geom_pos[self.plume_core_id] = gimbal_pivot - (core_half_len + 0.035) * z_nozzle
        self.model.geom_quat[self.plume_core_id] = q_wxyz
        self.model.geom_rgba[self.plume_core_id] = [1.0, 0.98, 0.90, 0.96]

        self.model.geom_size[self.plume_outer_id] = [outer_r, outer_half_len, 0.0]
        self.model.geom_pos[self.plume_outer_id] = gimbal_pivot - (outer_half_len + 0.030) * z_nozzle
        self.model.geom_quat[self.plume_outer_id] = q_wxyz
        self.model.geom_rgba[self.plume_outer_id] = [1.0, 1.0, 1.0, 0.55]

        if self.plume_light_id >= 0:
            glow = 1.4 * throttle * flicker
            self.model.light_diffuse[self.plume_light_id] = [1.0 * glow, 0.55 * glow, 0.18 * glow]

    def _compute_aero_forces(
        self,
        R_IB: np.ndarray,
        vel_I: np.ndarray,
        fin_x_rad: float,
        fin_y_rad: float,
        wind_I: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        v_rel_I = wind_I - vel_I
        v_rel_B = R_IB.T @ v_rel_I
        speed = float(np.linalg.norm(v_rel_B))
        if speed < 0.5:
            return np.zeros(3), np.zeros(3)

        rho = self.model.opt.density
        q_dyn = 0.5 * rho * speed * speed
        w_hat_B = v_rel_B / speed

        nose_first = v_rel_B[2] <= 0.0
        v_axial = max(abs(v_rel_B[2]), 1.0)
        alpha_x = np.arctan2(v_rel_B[0], v_axial)
        alpha_y = np.arctan2(v_rel_B[1], v_axial)
        alpha_tot2 = alpha_x**2 + alpha_y**2

        if nose_first:
            s_drag, cd0, cl_a = 0.075, 0.38, 0.45
        else:
            s_drag, cd0, cl_a = self.booster.s_ref, self.booster.cd0, self.booster.cl_alpha

        cd = cd0 + self.booster.induced_k * (cl_a**2) * alpha_tot2
        f_drag_B = q_dyn * s_drag * cd * w_hat_B
        f_lift_B = np.array([
            -q_dyn * s_drag * cl_a * np.sin(alpha_x),
            -q_dyn * s_drag * cl_a * np.sin(alpha_y),
            0.0,
        ])
        f_cop_I = R_IB @ (f_drag_B + f_lift_B)

        fx = float(np.clip(fin_x_rad, -self.booster.fin_max_rad, self.booster.fin_max_rad))
        fy = float(np.clip(fin_y_rad, -self.booster.fin_max_rad, self.booster.fin_max_rad))
        f_fin_B = np.array([
            2.0 * q_dyn * self.booster.fin_area_pair * self.booster.fin_cn_alpha * fy,
            -2.0 * q_dyn * self.booster.fin_area_pair * self.booster.fin_cn_alpha * fx,
            0.0,
        ])
        f_fin_I = R_IB @ f_fin_B
        return f_cop_I, f_fin_I

    def step(
        self,
        thrust_n: float,
        delta_x_rad: float,
        delta_y_rad: float,
        fin_x_rad: float,
        fin_y_rad: float,
        tau_rcs_nm: float,
        close_arms: bool = False,
        wind_I: np.ndarray | None = None,
    ) -> dict:
        dt = self.model.opt.timestep
        dx = float(np.clip(delta_x_rad, -self.booster.gimbal_max_rad, self.booster.gimbal_max_rad))
        dy = float(np.clip(delta_y_rad, -self.booster.gimbal_max_rad, self.booster.gimbal_max_rad))
        tau_rcs = float(np.clip(tau_rcs_nm, -self.booster.rcs_max_torque, self.booster.rcs_max_torque))

        if thrust_n > 0.0 and self.mass_kg > self.booster.m_dry:
            T = float(np.clip(thrust_n, self.booster.t_min, self.booster.t_max))
        else:
            T = 0.0

        self._update_plume_visuals(T, dx, dy)

        R_IB = self.data.xmat[self.booster_id].reshape(3, 3)
        vel_I = self.data.qvel[self.dof_adr : self.dof_adr + 3]
        w_I = np.zeros(3) if wind_I is None else np.asarray(wind_I, dtype=float)

        F_T_B = T * np.array([
            np.sin(dy),
            -np.sin(dx) * np.cos(dy),
            np.cos(dx) * np.cos(dy),
        ])
        F_T_I = R_IB @ F_T_B
        tau_rcs_I = R_IB @ np.array([0.0, 0.0, tau_rcs])
        f_cop_I, f_fin_I = self._compute_aero_forces(R_IB, vel_I, fin_x_rad, fin_y_rad, w_I)

        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_applyFT(
            self.model, self.data, F_T_I, tau_rcs_I,
            self.data.site_xpos[self.thrust_site_id], self.booster_id, self.data.qfrc_applied
        )
        mujoco.mj_applyFT(
            self.model, self.data, f_cop_I, np.zeros(3),
            self.data.site_xpos[self.cop_site_id], self.booster_id, self.data.qfrc_applied
        )
        mujoco.mj_applyFT(
            self.model, self.data, f_fin_I, np.zeros(3),
            self.data.site_xpos[self.fin_site_id], self.booster_id, self.data.qfrc_applied
        )

        if T > 0.0:
            self.mass_kg = max(self.booster.m_dry, self.mass_kg - self.booster.alpha_mdot * T * dt)
            self._sync_mass_properties()

        if close_arms:
            self.arms_closed = True
        if self.model.nu >= 2:
            self.data.ctrl[:2] = [0.44, 0.44] if self.arms_closed else [0.0, 0.0]
            if not hasattr(self, "_fin_act_ids"):
                self._fin_act_ids = [
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                    for name in ("act_fin_px", "act_fin_nx", "act_fin_py", "act_fin_ny")
                ]
            if all(aid >= 0 for aid in self._fin_act_ids):
                self.data.ctrl[self._fin_act_ids[0]] = fin_x_rad
                self.data.ctrl[self._fin_act_ids[1]] = fin_x_rad
                self.data.ctrl[self._fin_act_ids[2]] = fin_y_rad
                self.data.ctrl[self._fin_act_ids[3]] = fin_y_rad

        mujoco.mj_step(self.model, self.data)
        return self.get_state()

    def get_state(self) -> dict:
        q0 = self.qpos_adr
        d0 = self.dof_adr
        R_IB = self.data.xmat[self.booster_id].reshape(3, 3)
        return {
            "time": float(self.data.time),
            "pos": self.data.qpos[q0 : q0 + 3].copy(),
            "quat_wxyz": self.data.qpos[q0 + 3 : q0 + 7].copy(),
            "vel": self.data.qvel[d0 : d0 + 3].copy(),
            "omega_B": self.data.qvel[d0 + 3 : d0 + 6].copy(),
            "R_IB": R_IB.copy(),
            "collar_pos": self.data.site_xpos[self.collar_site_id].copy(),
            "thrust_pos": self.data.site_xpos[self.thrust_site_id].copy(),
            "mass_kg": self.mass_kg,
            "props": self.booster.get_mass_properties(self.mass_kg),
        }
