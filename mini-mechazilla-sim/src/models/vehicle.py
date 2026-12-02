from dataclasses import dataclass
from pathlib import Path
import numpy as np
import yaml


@dataclass
class BoosterStateParams:
    mass_kg: float
    ixx_kgm2: float
    iyy_kgm2: float
    izz_kgm2: float
    com_station_m: float
    l_tvc_m: float
    l_cop_m: float
    l_fin_m: float
    mujoco_ipos_z_m: float


class BoosterModel:
    """Single source of truth for booster geometry, aerodynamics, mass depletion, and inertia."""

    def __init__(self, config_path: str | Path = "config/vehicle_params.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.height = self.cfg["airframe"]["overall_height_m"]
        self.geometric_mid_m = 0.5 * self.height

        mp = self.cfg["mass_properties"]
        self.m_wet = mp["wet_mass_kg"]
        self.m_dry = mp["dry_mass_kg"]
        self.m_prop = mp["usable_propellant_kg"]

        self.ixx_wet = mp["ixx_wet_kgm2"]
        self.ixx_dry = mp["ixx_dry_kgm2"]
        self.izz = mp["izz_kgm2"]

        self.com_wet = mp["com_station_wet_m"]
        self.com_dry = mp["com_station_dry_m"]

        st = self.cfg["stations_m"]
        self.tvc_station = st["tvc_pivot"]
        self.cop_station = 0.53  # Local z = -0.22 m (chine + body center of pressure)
        self.fin_station = st["grid_fin_hinge"]
        self.collar_station = st["collar_center"]
        self.collar_local_z = self.collar_station - self.geometric_mid_m  # +0.69 m

        prop = self.cfg["propulsion"]
        self.t_min = prop["thrust_min_n"]
        self.t_max = prop["thrust_max_n"]
        self.isp = prop["isp_nominal_s"]
        self.g0 = prop["g0_mps2"]
        self.alpha_mdot = 1.0 / (self.isp * self.g0)

        act = self.cfg["actuators"]
        self.gimbal_max_rad = np.deg2rad(act["gimbal_max_deg"])
        self.rcs_max_torque = (
            act["rcs_thruster_count"]
            * act["rcs_thrust_each_n"]
            * act["rcs_moment_arm_m"]
        )

        aero = self.cfg["aerodynamics"]
        self.s_ref = aero["reference_area_m2"]
        self.cl_alpha = aero["cl_alpha_per_rad"]
        self.cd0 = aero["cd0_tail_first"]
        self.induced_k = aero["induced_drag_k"]
        self.fin_max_rad = np.deg2rad(aero["grid_fin_max_deg"])
        self.fin_cn_alpha = aero["grid_fin_cn_alpha"]
        self.fin_area_pair = 2.0 * aero["grid_fin_area_each_m2"]

    def get_mass_properties(self, mass_kg: float) -> BoosterStateParams:
        m_clamped = float(np.clip(mass_kg, self.m_dry, self.m_wet))
        fill_frac = (m_clamped - self.m_dry) / self.m_prop

        ixx = self.ixx_dry + (self.ixx_wet - self.ixx_dry) * fill_frac
        com_station = self.com_dry + (self.com_wet - self.com_dry) * fill_frac

        return BoosterStateParams(
            mass_kg=m_clamped,
            ixx_kgm2=ixx,
            iyy_kgm2=ixx,
            izz_kgm2=self.izz,
            com_station_m=com_station,
            l_tvc_m=com_station - self.tvc_station,
            l_cop_m=self.cop_station - com_station,
            l_fin_m=self.fin_station - com_station,
            mujoco_ipos_z_m=com_station - self.geometric_mid_m,
        )
