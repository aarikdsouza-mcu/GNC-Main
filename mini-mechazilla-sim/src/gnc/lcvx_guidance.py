from pathlib import Path
from dataclasses import dataclass
import cvxpy as cp
import numpy as np
import yaml

from models.vehicle import BoosterModel


@dataclass
class GFoldTrajectory:
    t_grid: np.ndarray
    r_ref: np.ndarray
    v_ref: np.ndarray
    T_ref: np.ndarray
    m_ref: np.ndarray
    tf: float
    fuel_used_kg: float


class GFoldSolver:
    """Lossless Convexification (LCVx / GFOLD) minimum-fuel powered divert solver."""

    def __init__(
        self,
        booster: BoosterModel,
        mission_cfg_path: str | Path = "config/mission_profile.yaml",
    ):
        self.booster = booster
        with open(mission_cfg_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)["gfold_lcvx"]

        self.N = int(self.cfg["discretization_nodes"])
        self.theta_max = np.deg2rad(self.cfg["max_tilt_deg"])
        self.tan_gs = np.tan(np.deg2rad(self.cfg["glideslope_half_angle_deg"]))
        self.tf_min, self.tf_max = self.cfg["tf_bounds_s"]
        self.gs_iters = int(self.cfg["golden_search_iters"])

    def solve_fixed_tf(
        self,
        r0: np.ndarray,
        v0: np.ndarray,
        m0: float,
        rf: np.ndarray,
        vf: np.ndarray,
        tf: float,
    ) -> GFoldTrajectory | None:
        N = self.N
        dt = tf / N
        g = np.array([0.0, 0.0, -self.booster.g0])
        alpha = self.booster.alpha_mdot
        T_min = self.booster.t_min
        T_max = self.booster.t_max

        r = cp.Variable((3, N + 1))
        v = cp.Variable((3, N + 1))
        z = cp.Variable(N + 1)
        u = cp.Variable((3, N))
        sigma = cp.Variable(N)

        constraints = [
            r[:, 0] == r0,
            v[:, 0] == v0,
            z[0] == np.log(m0),
            r[:, N] == rf,
            v[:, N] == vf,
            u[:, N - 1] == np.array([0.0, 0.0, self.booster.g0]),
            z >= np.log(self.booster.m_dry),
        ]

        for k in range(N):
            tk = k * dt
            m_nom = max(m0 - alpha * 0.75 * T_max * tk, self.booster.m_dry)
            z0_k = np.log(m_nom)
            mu1 = T_min * np.exp(-z0_k)
            mu2 = T_max * np.exp(-z0_k)
            dz = z[k] - z0_k

            constraints += [
                r[:, k + 1] == r[:, k] + 0.5 * dt * (v[:, k] + v[:, k + 1]),
                v[:, k + 1] == v[:, k] + dt * (u[:, k] + g),
                z[k + 1] == z[k] - alpha * dt * sigma[k],
                cp.norm(u[:, k], 2) <= sigma[k],
                sigma[k] >= mu1 * (1.0 - dz + 0.5 * cp.square(dz)),
                sigma[k] <= mu2 * (1.0 - dz),
                u[2, k] >= sigma[k] * np.cos(self.theta_max),
                # Glideslope corridor above target catch altitude
                cp.norm(r[:2, k + 1] - rf[:2], 2) <= self.tan_gs * (r[2, k + 1] - rf[2] + 0.05),
                r[2, k + 1] >= rf[2],
            ]

        prob = cp.Problem(cp.Maximize(z[N]), constraints)
        prob.solve(solver=cp.CLARABEL)

        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or z.value is None:
            return None

        m_traj = np.exp(z.value)
        T_traj = u.value * m_traj[:-1]
        t_grid = np.linspace(0.0, tf, N + 1)
        return GFoldTrajectory(
            t_grid=t_grid,
            r_ref=r.value,
            v_ref=v.value,
            T_ref=T_traj,
            m_ref=m_traj,
            tf=tf,
            fuel_used_kg=float(m0 - m_traj[-1]),
        )

    def solve_optimal_tf(
        self,
        r0: np.ndarray,
        v0: np.ndarray,
        m0: float,
        rf: np.ndarray,
        vf: np.ndarray,
    ) -> GFoldTrajectory:
        """Golden-section search over time-of-flight tf to minimize propellant consumption."""
        phi = 0.5 * (np.sqrt(5.0) - 1.0)
        a, b = float(self.tf_min), float(self.tf_max)
        c = b - phi * (b - a)
        d = a + phi * (b - a)

        best_traj: GFoldTrajectory | None = None
        best_fuel = np.inf

        def eval_tf(tf_val: float) -> float:
            nonlocal best_traj, best_fuel
            traj = self.solve_fixed_tf(r0, v0, m0, rf, vf, tf_val)
            if traj is None:
                return 1e6
            if traj.fuel_used_kg < best_fuel:
                best_fuel = traj.fuel_used_kg
                best_traj = traj
            return traj.fuel_used_kg

        fc = eval_tf(c)
        fd = eval_tf(d)

        for _ in range(self.gs_iters):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = eval_tf(c)
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = eval_tf(d)

        if best_traj is None:
            raise RuntimeError("GFOLD/LCVx solver failed to find a feasible trajectory in tf_bounds_s.")
        return best_traj
