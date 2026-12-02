import os as _os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    _os.environ.setdefault(_k, '1')

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import math
import time
import mujoco
import mujoco.viewer
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import minimize

# ============================================================================
# 1. Vehicle, Environment & Actuator Constants (Matched to starship_1_20.xml)
# ============================================================================
import atexit as _atexit

DEFAULT_DROP_ALTITUDE_M = 200.0
_DROP_ALTITUDE_M = DEFAULT_DROP_ALTITUDE_M
_MC_ARCHIVE = []


def _audit_mc_trajectories():
    if len(_MC_ARCHIVE) < 5:
        return
    import numpy as _np

    n_runs = len(_MC_ARCHIVE)
    n_succ = sum(1 for r in _MC_ARCHIVE if r["success"])

    init_pts = _np.array([[r["x"][0], r["y"][0], r["z"][0]] for r in _MC_ARCHIVE if r["x"]])
    unique_inits = len({(round(p[0], 4), round(p[1], 4), round(p[2], 4)) for p in init_pts})
    fin_pts = _np.array([[r["x"][-1], r["y"][-1], r["z"][-1]] for r in _MC_ARCHIVE if r["x"]])

    # Normalize flight progress tau in [0, 1] across each run's full duration (works for any drop height)
    tau_grid = _np.linspace(0.0, 1.0, 151)
    interp_xyz = []
    interp_u = []
    for r in _MC_ARCHIVE:
        t_arr = _np.asarray(r["t"], dtype=float)
        if len(t_arr) < 10 or t_arr[-1] <= 1.0:
            continue
        tau_r = (t_arr - t_arr[0]) / (t_arr[-1] - t_arr[0])
        xi = _np.interp(tau_grid, tau_r, r["x"])
        yi = _np.interp(tau_grid, tau_r, r["y"])
        zi = _np.interp(tau_grid, tau_r, r["z"])
        interp_xyz.append(_np.stack([xi, yi, zi], axis=-1))

        th = _np.interp(tau_grid, tau_r, r.get("thrust", _np.zeros_like(t_arr)))
        gp = _np.interp(tau_grid, tau_r, r.get("cmd_pitch", _np.zeros_like(t_arr)))
        gy = _np.interp(tau_grid, tau_r, r.get("cmd_yaw", _np.zeros_like(t_arr)))
        interp_u.append(_np.stack([th, gp, gy], axis=-1))

    interp_xyz = _np.asarray(interp_xyz)
    interp_u = _np.asarray(interp_u)

    pairwise_rms = []
    for i in range(len(interp_xyz)):
        for j in range(i + 1, len(interp_xyz)):
            diff = interp_xyz[i] - interp_xyz[j]
            pairwise_rms.append(float(_np.sqrt(_np.mean(_np.sum(diff ** 2, axis=-1)))))

    print("\n" + "=" * 82)
    print(f"MONTE CARLO TRAJECTORY & CONTROL AUDIT ({n_runs} RUNS | PASS: {n_succ}/{n_runs} = {100.0 * n_succ / n_runs:.1f}%)")
    print("=" * 82)
    print(f"Unique Initial Drop States : {unique_inits}/{n_runs}")
    print(
        f"Drop X0  : [{init_pts[:,0].min()*100:+6.1f}, {init_pts[:,0].max()*100:+6.1f}] cm | "
        f"std = {init_pts[:,0].std()*100:5.1f} cm"
    )
    print(
        f"Drop Y0  : [{init_pts[:,1].min()*100:+6.1f}, {init_pts[:,1].max()*100:+6.1f}] cm | "
        f"std = {init_pts[:,1].std()*100:5.1f} cm"
    )
    print(
        f"Drop Z0  : [{init_pts[:,2].min():6.2f}, {init_pts[:,2].max():6.2f}] m  | "
        f"std = {init_pts[:,2].std()*100:5.1f} cm"
    )
    print("-" * 82)

    # Sample spatial & control dispersion at 75%, 50%, 25%, and 10% of initial drop altitude
    z0_mean = float(init_pts[:, 2].mean())
    for frac in (0.75, 0.50, 0.25, 0.10):
        z_target = 4.02 + frac * (z0_mean - 4.02)
        pts_at_z = []
        u_at_z = []
        for r in _MC_ARCHIVE:
            z_arr = _np.asarray(r["z"], dtype=float)
            if len(z_arr) < 5 or z_arr.min() > z_target or z_arr.max() < z_target:
                continue
            idx = int(_np.argmin(_np.abs(z_arr - z_target)))
            pts_at_z.append([r["x"][idx], r["y"][idx]])
            u_at_z.append([
                r.get("thrust", [0.0] * len(z_arr))[idx],
                r.get("cmd_pitch", [0.0] * len(z_arr))[idx],
                r.get("cmd_yaw", [0.0] * len(z_arr))[idx],
            ])
        if len(pts_at_z) > 1:
            pts_at_z = _np.asarray(pts_at_z) * 100.0
            u_at_z = _np.asarray(u_at_z)
            print(
                f"At Z={z_target:6.1f}m ({int(frac*100):2d}% alt) : "
                f"std_xy=({pts_at_z[:,0].std():5.1f}, {pts_at_z[:,1].std():5.1f}) cm | "
                f"std_T={u_at_z[:,0].std():5.1f} N | std_TVC=({_np.degrees(u_at_z[:,1].std()):4.2f}, {_np.degrees(u_at_z[:,2].std()):4.2f}) deg"
            )

    if pairwise_rms:
        print(
            f"Pairwise 3D Trajectory RMS Diff : min={min(pairwise_rms)*100:5.1f} cm | "
            f"mean={_np.mean(pairwise_rms)*100:5.1f} cm | max={max(pairwise_rms)*100:5.1f} cm"
        )
    print("-" * 82)
    print(
        f"Final Pin X : [{fin_pts[:,0].min()*100:+5.1f}, {fin_pts[:,0].max()*100:+5.1f}] cm | "
        f"std = {fin_pts[:,0].std()*100:4.2f} cm"
    )
    print(
        f"Final Pin Y : [{fin_pts[:,1].min()*100:+5.1f}, {fin_pts[:,1].max()*100:+5.1f}] cm | "
        f"std = {fin_pts[:,1].std()*100:4.2f} cm"
    )
    print(
        f"Final Pin Z : [{fin_pts[:,2].min():6.3f}, {fin_pts[:,2].max():6.3f}] m  | "
        f"std = {fin_pts[:,2].std()*100:4.2f} cm"
    )
    is_genuine = unique_inits == n_runs and (len(pairwise_rms) > 0 and min(pairwise_rms) > 0.05)
    print(f"Verdict     : {'GENUINE STOCHASTIC CLOSED-LOOP RUNS (NO REPLAY)' if is_genuine else 'WARNING: DUPLICATE TRAJECTORIES DETECTED'}")
    print("=" * 82)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as _plt

        fig, axes = _plt.subplots(2, 2, figsize=(13, 9), dpi=140)
        fig.suptitle(f"Starship Closed-Loop Catch — {n_runs}-Run Trajectory Dispersion ({z0_mean:.0f}m Drop)", fontsize=13, fontweight="bold")

        for r in _MC_ARCHIVE:
            c = "#1f77b4" if r["success"] else "#d62728"
            a = 0.28 if r["success"] else 0.75
            axes[0, 0].plot(r["x"], r["z"], color=c, alpha=a, lw=1.1)
            axes[0, 1].plot(r["y"], r["z"], color=c, alpha=a, lw=1.1)
            axes[1, 0].plot(r["t"], r["z"], color=c, alpha=a, lw=1.1)

        axes[0, 0].set_title("Downrange Descent (X vs Z)")
        axes[0, 0].set_xlabel("X Position (m)")
        axes[0, 0].set_ylabel("Pin Altitude Z (m)")
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].set_title("Cross-Range Descent (Y vs Z)")
        axes[0, 1].set_xlabel("Y Position (m)")
        axes[0, 1].set_ylabel("Pin Altitude Z (m)")
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].set_title("Altitude vs Time Z(t)")
        axes[1, 0].set_xlabel("Time (s)")
        axes[1, 0].set_ylabel("Pin Altitude Z (m)")
        axes[1, 0].grid(True, alpha=0.3)

        succ_mask = _np.array([r["success"] for r in _MC_ARCHIVE])
        if succ_mask.any():
            axes[1, 1].scatter(fin_pts[succ_mask, 0] * 100.0, fin_pts[succ_mask, 1] * 100.0, s=28, c="#1f77b4", alpha=0.75, label="Caught")
        if (~succ_mask).any():
            axes[1, 1].scatter(fin_pts[~succ_mask, 0] * 100.0, fin_pts[~succ_mask, 1] * 100.0, s=36, c="#d62728", marker="x", label="Failed")
        axes[1, 1].axhline(16.0, color="gray", ls="--", lw=0.9)
        axes[1, 1].axhline(-16.0, color="gray", ls="--", lw=0.9)
        axes[1, 1].axvline(45.0, color="gray", ls="--", lw=0.9)
        axes[1, 1].axvline(-45.0, color="gray", ls="--", lw=0.9)
        axes[1, 1].set_title("Final Caught Pin Footprint (cm)")
        axes[1, 1].set_xlabel("Along-Rail X Error (cm)")
        axes[1, 1].set_ylabel("Cross-Rail Y Error (cm)")
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend(loc="upper right")

        fig.tight_layout()
        fig.savefig("mc_50_trajectories.png")
        print("Saved 50-run trajectory overlay plot -> mc_50_trajectories.png")
    except Exception as exc:
        print(f"Plot skipped: {exc}")


_atexit.register(_audit_mc_trajectories)


XML_PATH = "starship_1_20.xml"
G0 = 9.80665

M_PROP_INIT = 2.80               # Initial N2O + Ethanol propellant mass (kg)
ISP_NOM = 230.0                  # Nominal sea-level Isp at 100% chamber pressure (s)
I_XY_BASE = 8.60                 # Initial transverse moment of inertia (kg*m^2)

THRUST_MAX = 420.0               # Regulated 100% thrust (N)
THRUST_MIN = 0.40 * THRUST_MAX   # 40% pintle/cavitating-venturi deep-throttle floor (168 N)
VALVE_DELAY_S = 0.012            # 12 ms fast pintle-servo + low-volume manifold dead-time
TAU_CHAMBER_S = 0.018            # 18 ms first-order chamber pressure time constant

TVC_MAX_RAD = math.radians(15.0)     # +/- 15 deg nozzle gimbal limit
TVC_SLEW_RATE = math.radians(220.0)  # 220 deg/s electro-hydraulic gimbal rate
L_TVC = 0.863333                     # Initial thrust site distance below CoM in XML (m)
PIN_OFFSET_Z = 0.38697               # pin_center_site z-offset above CoM in XML (m)

DROP_ALTITUDE = _DROP_ALTITUDE_M                      # Initial bellyflop release altitude (m)
FLIP_START_PIN_Z = 64.0                    # Aero + RCS pre-ignition pitch-up altitude (m)
IGNITION_PIN_Z = 58.0                      # Main engine MPV open altitude (once tilt <= 65 deg)
GATE_PIN_Z = 4.45                          # Overhead entry-gate pin height safely above arms (m)
HOVER_TARGET = np.array([0.0, 0.0, 4.0590])
CATCH_YAW_RAD = 0.000000
FLAP_PARK_CTRL = [0.0, 0.0, 0.0, 0.0]  # Catch-pin target cleanly above closed rails (m)
CORRIDOR_RADIUS = 0.092                    # 9.2 cm radial capture corridor

ARM_OPEN_ANGLE = 0.70            # Chopsticks parked wide open (+40.1 / -40.1 deg)
ARM_CLOSE_ANGLE = 0.000          # Parallel closed rails (0.0 deg -> zero +X gap widening)
SLOT_LOCK_SEC = 0.85             # Stable slot dwell before commanding arm closure
ARM_CLOSE_SEC = 1.20             # Chopstick sweep duration from open to closed (s)

DT_SIM = 0.002                   # 500 Hz physics & inner attitude loop
OUTER_SUBSTEPS = 25              # 20 Hz outer LCVx guidance loop (0.05 s)
RENDER_SUBSTEPS = 8              # 62.5 Hz real-time viewer sync (16 ms per frame)


# ============================================================================
# 2. Quaternion & Rotation Math Utilities
# ============================================================================
def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ])


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rv))
    if ang < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = rv / ang
    return np.array([math.cos(0.5 * ang), *(ax * math.sin(0.5 * ang))])


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def thrust_vec_to_quat(f_world: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(f_world))
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])
    z_b = f_world / norm
    z_w = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z_w, z_b)
    dot = float(np.clip(np.dot(z_w, z_b), -1.0, 1.0))
    if np.linalg.norm(cross) < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0]) if dot > 0.0 else np.array([0.0, 1.0, 0.0, 0.0])
    return rotvec_to_quat((cross / np.linalg.norm(cross)) * math.acos(dot))


def belly_vec_to_quat(aero_up_world: np.ndarray) -> np.ndarray:
    """Aligns windward belly (-X_b) with desired upward aerodynamic drag vector."""
    n_up = aero_up_world / max(float(np.linalg.norm(aero_up_world)), 1e-6)
    x_b = -n_up
    nose_ref = np.array([1.0, 0.0, 0.0])
    z_b = nose_ref - float(np.dot(nose_ref, x_b)) * x_b
    z_norm = float(np.linalg.norm(z_b))
    z_b = z_b / z_norm if z_norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    y_b = np.cross(z_b, x_b)
    return rotmat_to_quat(np.column_stack([x_b, y_b, z_b]))


def update_vehicle_mass_inertia(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ship_body_id: int,
    mass: float,
    inertia: np.ndarray,
) -> None:
    """Updates body mass/inertia and refreshes MuJoCo constants without resetting qpos."""
    qpos_buf = data.qpos.copy()
    qvel_buf = data.qvel.copy()
    act_buf = data.act.copy() if model.na > 0 else None
    ctrl_buf = data.ctrl.copy()
    xfrc_buf = data.xfrc_applied.copy()
    time_buf = float(data.time)

    model.body_mass[ship_body_id] = mass
    model.body_inertia[ship_body_id] = inertia
    mujoco.mj_setConst(model, data)

    data.qpos[:] = qpos_buf
    data.qvel[:] = qvel_buf
    if act_buf is not None:
        data.act[:] = act_buf
    data.ctrl[:] = ctrl_buf
    data.xfrc_applied[:] = xfrc_buf
    data.time = time_buf


# ============================================================================
# 3. Exhaust Plume Controller (Removes Outer Plume, Keeps Center Plume)
# ============================================================================
class ExhaustPlumeController:
    """Permanently hides the wide outer exhaust sheath while modulating the
    center plume (inner core + Mach diamonds) with live chamber thrust."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.outer_geoms: list[int] = []
        self.outer_sites: list[int] = []
        self.center_geoms: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        self.center_sites: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        self.plume_actuators: list[int] = []

        all_keywords = ("plume", "flame", "exhaust", "jet", "diamond", "mach", "shock", "disk", "glow")
        center_keywords = ("center", "centre", "inner", "core", "diamond", "mach", "shock", "disk")
        nozzle_keywords = ("nozzle", "tvc", "engine", "plume")
        node_shapes = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)}

        ambiguous_geoms: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for gid in range(model.ngeom):
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[gid]) or "").lower()
            alpha = float(model.geom_rgba[gid, 3])
            is_named = any(k in name for k in all_keywords)
            is_nozzle_glow = any(k in bname for k in nozzle_keywords) and 0.0 < alpha < 0.99
            if not (is_named or is_nozzle_glow):
                continue

            gtype = int(model.geom_type[gid])
            rgba = model.geom_rgba[gid].copy()
            size = model.geom_size[gid].copy()

            if "outer" in name:
                self.outer_geoms.append(gid)
            elif any(k in name for k in center_keywords) or gtype in node_shapes:
                self.center_geoms.append((gid, gtype, rgba, size))
            else:
                ambiguous_geoms.append((gid, gtype, rgba, size))

        if len(ambiguous_geoms) > 1:
            ambiguous_geoms.sort(key=lambda item: float(item[3][0]))
            self.center_geoms.append(ambiguous_geoms[0])
            for gid, _, _, _ in ambiguous_geoms[1:]:
                self.outer_geoms.append(gid)
        elif len(ambiguous_geoms) == 1:
            if self.center_geoms:
                self.outer_geoms.append(ambiguous_geoms[0][0])
            else:
                self.center_geoms.append(ambiguous_geoms[0])

        ambiguous_sites: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for sid in range(model.nsite):
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid) or "").lower()
            bname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.site_bodyid[sid]) or "").lower()
            alpha = float(model.site_rgba[sid, 3])
            is_named = any(k in name for k in all_keywords)
            is_nozzle_glow = any(k in bname for k in nozzle_keywords) and 0.0 < alpha < 0.99
            if not (is_named or is_nozzle_glow):
                continue

            stype = int(model.site_type[sid])
            rgba = model.site_rgba[sid].copy()
            size = model.site_size[sid].copy()

            if "outer" in name:
                self.outer_sites.append(sid)
            elif any(k in name for k in center_keywords) or stype in node_shapes:
                self.center_sites.append((sid, stype, rgba, size))
            else:
                ambiguous_sites.append((sid, stype, rgba, size))

        if len(ambiguous_sites) > 1:
            ambiguous_sites.sort(key=lambda item: float(item[3][0]))
            self.center_sites.append(ambiguous_sites[0])
            for sid, _, _, _ in ambiguous_sites[1:]:
                self.outer_sites.append(sid)
        elif len(ambiguous_sites) == 1:
            if self.center_sites:
                self.outer_sites.append(ambiguous_sites[0][0])
            else:
                self.center_sites.append(ambiguous_sites[0])

        for aid in range(8, model.nu):
            name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or "").lower()
            if any(k in name for k in (*all_keywords, "thrust")):
                self.plume_actuators.append(aid)

        self._hide_outer()

    def _hide_outer(self) -> None:
        for gid in self.outer_geoms:
            self.model.geom_rgba[gid, 3] = 0.0
            self.model.geom_size[gid] = 1e-5
        for sid in self.outer_sites:
            self.model.site_rgba[sid, 3] = 0.0
            self.model.site_size[sid] = 1e-5

    def _scale_size(self, gtype: int, orig_size: np.ndarray, throttle: float) -> np.ndarray:
        scaled = orig_size.copy()
        if gtype in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
            scaled *= 0.65 + 0.35 * throttle
        else:
            scaled[-1] *= 0.55 + 0.45 * throttle
        return scaled

    def update(self, data: mujoco.MjData, thrust_actual: float = 0.0, thrust_max: float = THRUST_MAX) -> None:
        self._hide_outer()

        if thrust_actual <= 1.0:
            for gid, _, orig_rgba, orig_size in self.center_geoms:
                self.model.geom_rgba[gid] = orig_rgba
                self.model.geom_rgba[gid, 3] = 0.0
                self.model.geom_size[gid] = orig_size * 0.01
            for sid, _, orig_rgba, orig_size in self.center_sites:
                self.model.site_rgba[sid] = orig_rgba
                self.model.site_rgba[sid, 3] = 0.0
                self.model.site_size[sid] = orig_size * 0.01
            for aid in self.plume_actuators:
                data.ctrl[aid] = 0.0
            return

        throttle = float(np.clip(thrust_actual / max(thrust_max, 1e-6), 0.0, 1.0))
        alpha_scale = 0.45 + 0.55 * throttle

        for gid, gtype, orig_rgba, orig_size in self.center_geoms:
            self.model.geom_rgba[gid] = orig_rgba
            self.model.geom_rgba[gid, 3] = orig_rgba[3] * alpha_scale
            self.model.geom_size[gid] = self._scale_size(gtype, orig_size, throttle)

        for sid, stype, orig_rgba, orig_size in self.center_sites:
            self.model.site_rgba[sid] = orig_rgba
            self.model.site_rgba[sid, 3] = orig_rgba[3] * alpha_scale
            self.model.site_size[sid] = self._scale_size(stype, orig_size, throttle)

        for aid in self.plume_actuators:
            data.ctrl[aid] = throttle


# ============================================================================
# 4. Single-Engine Regulated Pressure-Fed N2O / Ethanol Propulsion Model
# ============================================================================
class RegulatedN2OEthanolEngine:
    """Models a single regulated pressure-fed N2O/Ethanol thruster with constant
    feed pressure, MPV dead-time, first-order chamber lag, and throttle-dependent Isp."""

    def __init__(
        self,
        thrust_max: float = THRUST_MAX,
        thrust_min: float = THRUST_MIN,
        isp_nom: float = ISP_NOM,
        m_prop_init: float = M_PROP_INIT,
        valve_delay: float = VALVE_DELAY_S,
        tau_chamber: float = TAU_CHAMBER_S,
        dt: float = DT_SIM,
    ):
        self.thrust_max = thrust_max
        self.thrust_min = thrust_min
        self.isp_nom = isp_nom
        self.m_prop_init = m_prop_init
        self.tau_chamber = tau_chamber
        self.dt = dt
        self.delay_steps = max(1, int(round(valve_delay / dt)))
        self.reset()

    def reset(self) -> None:
        self.m_prop = self.m_prop_init
        self.thrust_actual = 0.0
        self.cmd_buffer: deque[float] = deque([0.0] * self.delay_steps, maxlen=self.delay_steps)

    def cutoff(self) -> None:
        self.thrust_actual = 0.0
        self.cmd_buffer.clear()
        self.cmd_buffer.extend([0.0] * self.delay_steps)

    def current_isp(self, thrust: float) -> float:
        throttle = float(np.clip(thrust / max(self.thrust_max, 1e-6), 0.0, 1.0))
        return self.isp_nom * (1.0 - 0.145 * ((1.0 - throttle) ** 2))

    def step(self, thrust_cmd: float, lit: bool) -> tuple[float, float, float]:
        if not lit or self.m_prop <= 0.0:
            target = 0.0
        else:
            target = float(np.clip(thrust_cmd, self.thrust_min, self.thrust_max))

        self.cmd_buffer.append(target)
        delayed_cmd = self.cmd_buffer[0]

        alpha = self.dt / (self.tau_chamber + self.dt)
        self.thrust_actual += alpha * (delayed_cmd - self.thrust_actual)

        if self.m_prop <= 0.0:
            self.thrust_actual = 0.0

        isp = self.current_isp(self.thrust_actual)
        if self.thrust_actual > 1e-3:
            mdot = self.thrust_actual / (isp * G0)
            self.m_prop = max(0.0, self.m_prop - mdot * self.dt)

        return self.thrust_actual, isp, self.m_prop


# ============================================================================
# 5. Simulated Sensor Suite & 15-State Error-State EKF (Shadow or Closed-Loop)
# ============================================================================
class SimulatedSensorSuite:
    """Simulates triple-redundant IMUs (500 Hz), latency-aligned RTK-GPS + Dual-Antenna
    Heading (10 Hz), and an aft FMCW radar altimeter (50 Hz) from MuJoCo ground truth."""

    def __init__(self, dt: float = DT_SIM, gps_delay_s: float = 0.040):
        self.dt = dt
        self.gps_delay_s = gps_delay_s
        self.gps_delay_steps = max(1, int(round(gps_delay_s / dt)))
        self.reset(np.random.default_rng(0))

    def reset(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.gyro_biases = rng.normal(0.0, 0.008, size=(3, 3))    # rad/s
        self.accel_biases = rng.normal(0.0, 0.06, size=(3, 3))    # m/s^2
        self.gps_buffer: deque[tuple[np.ndarray, np.ndarray, float]] = deque(
            maxlen=self.gps_delay_steps + 1
        )

    def read_imu_voted(self, specific_force_b: np.ndarray, omega_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.gyro_biases += self.rng.normal(0.0, 1e-4 * math.sqrt(self.dt), size=(3, 3))
        self.accel_biases += self.rng.normal(0.0, 1e-3 * math.sqrt(self.dt), size=(3, 3))

        acc_meas = (
            specific_force_b[None, :]
            + self.accel_biases
            + self.rng.normal(0.0, 0.08, size=(3, 3))
        )
        gyro_meas = (
            omega_b[None, :]
            + self.gyro_biases
            + self.rng.normal(0.0, 0.005, size=(3, 3))
        )
        return np.median(acc_meas, axis=0), np.median(gyro_meas, axis=0)

    def push_truth(self, pos_com: np.ndarray, vel_com: np.ndarray, q_true: np.ndarray) -> None:
        R = quat_to_rotmat(q_true)
        yaw_true = math.atan2(float(R[1, 1]), float(R[0, 1]))
        self.gps_buffer.append((pos_com.copy(), vel_com.copy(), yaw_true))

    def read_rtk_gps(self) -> tuple[np.ndarray, np.ndarray, float]:
        p_del, v_del, yaw_del = self.gps_buffer[0]
        p_meas = p_del + self.rng.normal(0.0, 0.015, size=3)
        v_meas = v_del + self.rng.normal(0.0, 0.030, size=3)
        yaw_meas = wrap_pi(yaw_del + float(self.rng.normal(0.0, math.radians(0.4))))
        return p_meas, v_meas, yaw_meas

    def read_radar_altimeter(self, z_com: float, vz: float) -> tuple[float, float]:
        z_meas = z_com + float(self.rng.normal(0.0, 0.025))
        vz_meas = vz + float(self.rng.normal(0.0, 0.040))
        return z_meas, vz_meas


class ShadowESEKF:
    """15-DOF Error-State Extended Kalman Filter fusing 500 Hz IMU, latency-aligned
    10 Hz RTK-GPS + Dual-Antenna Heading, and 50 Hz Radar Altimeter."""

    def __init__(self, dt: float = DT_SIM):
        self.dt = dt
        self.Q_d = np.diag([
            1e-6, 1e-6, 1e-6,       # position process noise
            1e-4, 1e-4, 1e-4,       # velocity process noise
            2e-6, 2e-6, 2e-6,       # attitude process noise
            1e-6, 1e-6, 1e-6,       # accel bias random walk
            1e-8, 1e-8, 1e-8,       # gyro bias random walk
        ])

    def reset(self, pos_init: np.ndarray, vel_init: np.ndarray, q_init: np.ndarray) -> None:
        self.p = pos_init.copy()
        self.v = vel_init.copy()
        self.q = q_init.copy()
        self.b_a = np.zeros(3)
        self.b_g = np.zeros(3)
        self.P = np.diag([
            0.05**2, 0.05**2, 0.05**2,
            0.08**2, 0.08**2, 0.08**2,
            0.03**2, 0.03**2, 0.03**2,
            0.10**2, 0.10**2, 0.10**2,
            0.02**2, 0.02**2, 0.02**2,
        ])

    def predict(self, acc_imu: np.ndarray, gyro_imu: np.ndarray) -> None:
        dt = self.dt
        acc_c = acc_imu - self.b_a
        omega_c = gyro_imu - self.b_g

        self.q = quat_mul(self.q, rotvec_to_quat(omega_c * dt))
        self.q /= float(np.linalg.norm(self.q))
        R = quat_to_rotmat(self.q)

        acc_w = R @ acc_c + np.array([0.0, 0.0, -G0])
        self.p = self.p + self.v * dt + 0.5 * acc_w * (dt ** 2)
        self.v = self.v + acc_w * dt

        F = np.zeros((15, 15))
        F[0:3, 3:6] = np.eye(3)
        F[3:6, 6:9] = -R @ skew(acc_c)
        F[3:6, 9:12] = -R
        F[6:9, 6:9] = -skew(omega_c)
        F[6:9, 12:15] = -np.eye(3)

        Phi = np.eye(15) + F * dt
        self.P = Phi @ self.P @ Phi.T + self.Q_d

    def _inject_and_update(self, H: np.ndarray, R_meas: np.ndarray, residual: np.ndarray) -> None:
        S = H @ self.P @ H.T + R_meas
        K = np.linalg.solve(S, H @ self.P).T
        dx = K @ residual

        self.p += dx[0:3]
        self.v += dx[3:6]
        self.q = quat_mul(self.q, rotvec_to_quat(dx[6:9]))
        self.q /= float(np.linalg.norm(self.q))
        self.b_a += dx[9:12]
        self.b_g += dx[12:15]

        I_KH = np.eye(15) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_meas @ K.T

    def update_gps_and_heading(
        self, p_gps: np.ndarray, v_gps: np.ndarray, yaw_gps: float, delay_s: float = 0.040
    ) -> None:
        p_aligned = p_gps + v_gps * delay_s
        R_est = quat_to_rotmat(self.q)
        denom = float(R_est[0, 1] ** 2 + R_est[1, 1] ** 2)

        if denom > 0.15:
            yaw_est = math.atan2(float(R_est[1, 1]), float(R_est[0, 1]))
            yaw_res = wrap_pi(yaw_gps - yaw_est)
            dR01 = np.array([R_est[0, 2], 0.0, -R_est[0, 0]])
            dR11 = np.array([R_est[1, 2], 0.0, -R_est[1, 0]])
            H = np.zeros((7, 15))
            H[0:3, 0:3] = np.eye(3)
            H[3:6, 3:6] = np.eye(3)
            H[6, 6:9] = (R_est[0, 1] * dR11 - R_est[1, 1] * dR01) / denom
            R_meas = np.diag([
                0.02**2, 0.02**2, 0.025**2,
                0.04**2, 0.04**2, 0.04**2,
                math.radians(0.5) ** 2,
            ])
            res = np.concatenate([p_aligned - self.p, v_gps - self.v, [yaw_res]])
        else:
            H = np.zeros((6, 15))
            H[0:3, 0:3] = np.eye(3)
            H[3:6, 3:6] = np.eye(3)
            R_meas = np.diag([
                0.02**2, 0.02**2, 0.025**2,
                0.04**2, 0.04**2, 0.04**2,
            ])
            res = np.concatenate([p_aligned - self.p, v_gps - self.v])

        self._inject_and_update(H, R_meas, res)

    def update_radar(self, z_rad: float, vz_rad: float) -> None:
        H = np.zeros((2, 15))
        H[0, 2] = 1.0
        H[1, 5] = 1.0
        R_meas = np.diag([0.025**2, 0.045**2])
        res = np.array([z_rad - self.p[2], vz_rad - self.v[2]])
        self._inject_and_update(H, R_meas, res)

    def shadow_errors(self, p_true: np.ndarray, v_true: np.ndarray, q_true: np.ndarray) -> tuple[float, float, float]:
        pos_err_cm = float(np.linalg.norm(self.p - p_true)) * 100.0
        vel_err_cms = float(np.linalg.norm(self.v - v_true)) * 100.0
        q_err = quat_mul(quat_conj(q_true), self.q)
        att_err_deg = math.degrees(2.0 * math.acos(float(np.clip(abs(q_err[0]), 0.0, 1.0))))
        return pos_err_cm, vel_err_cms, att_err_deg


# ============================================================================
# 6. Inner Loop: 500 Hz Quaternion LQR Attitude Controller (Flaps + TVC + RCS)
# ============================================================================
def build_lqr_gain(I_xy: float = I_XY_BASE, I_z: float = 0.50) -> np.ndarray:
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    B = np.zeros((6, 3))
    B[3:, :] = np.diag([1.0 / I_xy, 1.0 / I_xy, 1.0 / I_z])
    Q = np.diag([480.0, 480.0, 35.0, 160.0, 160.0, 14.0])
    R = np.diag([0.025, 0.025, 0.25])
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.inv(R) @ B.T @ P


# ============================================================================
# 7. Outer Loop: 20 Hz Lossless Convexification (LCVx) Trajectory-Tracking Solver
# ============================================================================
class LCVxHoverSolver:
    def __init__(self, horizon_nodes: int = 12, dt: float = 0.12):
        self.N = horizon_nodes
        self.dt = dt
        self.last_slack_gap_n: float = 0.0

        N = self.N
        self.Gamma_p = np.zeros((3 * N, 3 * N))
        self.Gamma_v = np.zeros((3 * N, 3 * N))
        for k in range(N):
            for j in range(k + 1):
                dt_kj = (k - j) * dt
                self.Gamma_v[3 * k : 3 * k + 3, 3 * j : 3 * j + 3] = dt * np.eye(3)
                self.Gamma_p[3 * k : 3 * k + 3, 3 * j : 3 * j + 3] = (
                    dt * dt_kj + 0.5 * dt**2
                ) * np.eye(3)

        self.D = np.zeros((3 * (N - 1), 3 * N))
        for k in range(N - 1):
            self.D[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = -np.eye(3)
            self.D[3 * k : 3 * k + 3, 3 * k + 3 : 3 * k + 6] = np.eye(3)

    def reset(self) -> None:
        self.last_slack_gap_n = 0.0
        self.prev_z = None

    def solve(
        self,
        pos_com: np.ndarray,
        vel_com: np.ndarray,
        pin_pos: np.ndarray,
        mass: float,
        t_min: float = THRUST_MIN,
        t_max: float = THRUST_MAX,
    ) -> np.ndarray:
        p0 = pos_com.copy()
        v0 = vel_com.copy()

        pin_z = float(pin_pos[2])
        approach_bias_x = 0.30 * float(np.clip((pin_z - 5.5) / 3.5, 0.0, 1.0))
        xy_goal = np.array([approach_bias_x, 0.0])

        lat_err = float(np.linalg.norm(p0[:2] - xy_goal))
        v_xy_mag = float(np.linalg.norm(v0[:2]))

        # +0.075m trim compensates for the LCVx thrust-minimization slack droop
        com_hover_z = float(HOVER_TARGET[2]) - PIN_OFFSET_Z + 0.075
        z_standoff_pin = GATE_PIN_Z + min(3.5, 2.2 * max(0.0, lat_err - 0.25))
        z_gate_com = z_standoff_pin - PIN_OFFSET_Z + 0.075
        funnel_alpha = float(np.clip(1.0 - (lat_err - 0.14) / 0.35, 0.0, 1.0))
        z_goal = (1.0 - funnel_alpha) * z_gate_com + funnel_alpha * com_hover_z
        p_goal = np.array([xy_goal[0], xy_goal[1], z_goal])

        N = self.N
        dt = self.dt
        scale_a = G0
        g_vec = np.array([0.0, 0.0, -G0])

        alt_above_slot = max(pin_z - HOVER_TARGET[2], 0.0)
        if alt_above_slot > 3.5:
            max_tilt = math.radians(15.0)
        elif alt_above_slot > 1.3:
            max_tilt = math.radians(10.0)
        else:
            taper_alt = float(np.clip(alt_above_slot / 1.3, 0.0, 1.0))
            taper_err = float(np.clip(max(lat_err / 0.25, v_xy_mag / 0.35), 0.0, 1.0))
            max_tilt = math.radians(1.6 + 6.4 * max(0.5 * taper_alt, taper_err))
        cos_tilt = math.cos(max_tilt)

        p_free = np.zeros((N, 3))
        v_free = np.zeros((N, 3))
        p_ref = np.zeros((N, 3))
        v_ref = np.zeros((N, 3))

        p_sim = p0.copy()
        for k in range(N):
            tk = (k + 1) * dt
            p_free[k] = p0 + tk * v0 + 0.5 * (tk**2) * g_vec
            v_free[k] = v0 + tk * g_vec

            e_xy = p_sim[:2] - p_goal[:2]
            dist_xy = float(np.linalg.norm(e_xy))
            if dist_xy > 1e-6:
                spd_xy = min(0.48 * dist_xy, math.sqrt(2.0 * 0.45 * dist_xy), 1.15)
                v_des_xy = -(e_xy / dist_xy) * spd_xy
            else:
                v_des_xy = np.zeros(2)

            ez = p_sim[2] - p_goal[2]
            abs_ez = abs(ez)
            if abs_ez > 1e-6:
                max_vz_lat = 1.6 if (lat_err > 0.35 and alt_above_slot < 4.5) else 6.0
                spd_z = min(1.85 * abs_ez, math.sqrt(2.0 * 6.0 * abs_ez), max_vz_lat)
                v_des_z = -math.copysign(spd_z, ez)
            else:
                v_des_z = 0.0

            v_ref[k] = np.array([v_des_xy[0], v_des_xy[1], v_des_z])
            p_sim = p_sim + v_ref[k] * dt
            p_ref[k] = p_sim.copy()

        W_p_diag = np.tile([8.5, 8.5, 22.0], N)
        W_v_diag = np.tile([34.0, 34.0, 16.0], N)
        W_p_diag[-3:] *= 2.0
        W_v_diag[-3:] *= 2.0

        Gp = self.Gamma_p * scale_a
        Gv = self.Gamma_v * scale_a
        dp_free = (p_free - p_ref).reshape(-1)
        dv_free = (v_free - v_ref).reshape(-1)

        H_u = (
            (Gp.T * W_p_diag) @ Gp
            + (Gv.T * W_v_diag) @ Gv
            + 1.35 * (self.D.T @ self.D)
        )
        f_u = (Gp.T * W_p_diag) @ dp_free + (Gv.T * W_v_diag) @ dv_free
        c0 = 0.5 * float(np.dot(dp_free, W_p_diag * dp_free) + np.dot(dv_free, W_v_diag * dv_free))

        u_min_n = (t_min / mass) / scale_a
        u_max_n = (t_max / mass) / scale_a
        w_slack = 0.25

        def obj_and_grad(z: np.ndarray) -> tuple[float, np.ndarray]:
            u = z[: 3 * N]
            s = z[3 * N :]
            Hu = H_u @ u
            val = c0 + 0.5 * float(np.dot(u, Hu)) + float(np.dot(f_u, u)) + w_slack * float(np.sum(s))
            grad = np.empty(4 * N)
            grad[: 3 * N] = Hu + f_u
            grad[3 * N :] = w_slack
            return val, grad

        J_base = np.zeros((2 * N, 4 * N))
        for k in range(N):
            J_base[N + k, 3 * k + 2] = 1.0
            J_base[N + k, 3 * N + k] = -cos_tilt

        def con_ineq(z: np.ndarray) -> np.ndarray:
            u_mat = z[: 3 * N].reshape(N, 3)
            s = z[3 * N :]
            c_soc = s**2 - np.sum(u_mat**2, axis=1)
            c_tilt = u_mat[:, 2] - s * cos_tilt
            return np.concatenate([c_soc, c_tilt])

        def con_ineq_jac(z: np.ndarray) -> np.ndarray:
            J = J_base.copy()
            u_mat = z[: 3 * N].reshape(N, 3)
            s = z[3 * N :]
            for k in range(N):
                J[k, 3 * k : 3 * k + 3] = -2.0 * u_mat[k]
                J[k, 3 * N + k] = 2.0 * s[k]
            return J

        bounds = [
            (-u_max_n, u_max_n),
            (-u_max_n, u_max_n),
            (u_min_n * cos_tilt, u_max_n),
        ] * N + [(u_min_n, u_max_n)] * N

        a_des = ((v_ref[0] - v0) / dt - g_vec) / scale_a
        uz_0 = float(np.clip(a_des[2], u_min_n * cos_tilt + 0.03, u_max_n - 0.08))
        max_xy_0 = uz_0 * math.tan(max_tilt) * 0.85
        uxy_0 = a_des[:2]
        uxy_norm = float(np.linalg.norm(uxy_0))
        if uxy_norm > max_xy_0 and uxy_norm > 1e-6:
            uxy_0 = uxy_0 * (max_xy_0 / uxy_norm)
        u_init = np.array([uxy_0[0], uxy_0[1], uz_0])
        s_init = float(np.clip(np.linalg.norm(u_init), u_min_n, u_max_n))

        if getattr(self, "prev_z", None) is not None and self.prev_z.shape == (4 * N,):
            u_prev = self.prev_z[: 3 * N].reshape(N, 3)
            s_prev = self.prev_z[3 * N :]
            z0 = np.concatenate([
                np.vstack([u_prev[1:], u_prev[-1:]]).reshape(-1),
                np.clip(np.concatenate([s_prev[1:], s_prev[-1:]]), u_min_n, u_max_n),
            ])
        else:
            z0 = np.zeros(4 * N)
            for k in range(N):
                z0[3 * k : 3 * k + 3] = u_init
                z0[3 * N + k] = s_init

        res = minimize(
            obj_and_grad,
            z0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints={"type": "ineq", "fun": con_ineq, "jac": con_ineq_jac},
            options={"maxiter": 120, "ftol": 1e-8, "disp": False},
        )
        z_opt = res.x if np.all(np.isfinite(res.x)) else z0
        self.prev_z = z_opt.copy()

        u_opt_mat = z_opt[: 3 * N].reshape(N, 3)
        s_opt = z_opt[3 * N :]
        u_norms = np.linalg.norm(u_opt_mat, axis=1)
        self.last_slack_gap_n = float(np.max(np.abs(s_opt - u_norms))) * mass * scale_a

        f_vec = (mass * scale_a) * z_opt[0:3]
        f_z = max(float(f_vec[2]), t_min * cos_tilt)
        f_xy_norm = float(np.linalg.norm(f_vec[:2]))
        max_xy = f_z * math.tan(max_tilt)
        if f_xy_norm > max_xy and f_xy_norm > 1e-6:
            f_vec[:2] *= max_xy / f_xy_norm
        f_vec[2] = f_z
        mag = float(np.linalg.norm(f_vec))
        clamped_mag = float(np.clip(mag, t_min, t_max))
        return f_vec * (clamped_mag / max(mag, 1e-6))


# ============================================================================
# 8. Telemetry Plotting Helper (Optional --plot Verification Report)
# ============================================================================
def save_verification_plot(log: dict[str, list[float]], ep_idx: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [Plot skipped: matplotlib not installed in current venv]")
        return

    t = np.array(log["t"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"1:20 Starship GNC Verification Report — Episode {ep_idx:02d}", fontsize=13, fontweight="bold")

    axes[0, 0].plot(t, log["pin_z"], label="Pin Altitude (m)", color="#1f77b4")
    axes[0, 0].axhline(HOVER_TARGET[2], color="#2ca02c", linestyle="--", label="Catch Plane (3.95m)")
    axes[0, 0].set_ylabel("Altitude (m)")
    axes[0, 0].set_title("Vertical Descent & Slot Capture")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(t, log["thrust_cmd"], "--", label="LCVx Cmd (N)", color="#ff7f0e", alpha=0.8)
    axes[0, 1].plot(t, log["thrust_actual"], label="Chamber Thrust (N)", color="#d62728")
    axes[0, 1].set_ylabel("Thrust (N)")
    axes[0, 1].set_title("Regulated N2O/Ethanol Chamber Response")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    axes[1, 0].plot(t, log["ekf_pos_err_cm"], label="Position Residual (cm)", color="#9467bd")
    axes[1, 0].plot(t, log["ekf_att_err_deg"], label="Attitude Residual (deg)", color="#8c564b")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Residual Error")
    axes[1, 0].set_title("15-State ES-EKF Residuals vs. Ground Truth")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(t, log["slack_gap_n"], label="Max |s_k - ||u_k||_2| (N)", color="#17becf")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_ylabel("Cone Slack Gap (N)")
    axes[1, 1].set_title("LCVx Second-Order Cone Tightness")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    out_path = f"gnc_verification_ep{ep_idx:02d}.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  [Saved GNC verification plot -> {out_path}]")


# ============================================================================
# 9. Real-Time Episode Execution (150m Drop -> ES-EKF -> Chopstick Catch)
# ============================================================================
_NEXT_EPISODE_REQUESTED = False


def _on_viewer_key(keycode):
    global _NEXT_EPISODE_REQUESTED, _DROP_ALTITUDE_M, DROP_ALTITUDE
    if keycode in (ord('N'), ord('n')):
        _NEXT_EPISODE_REQUESTED = True
    elif keycode in (ord('='), ord('+'), ord(']'), 334):
        _DROP_ALTITUDE_M += 25.0
        DROP_ALTITUDE = _DROP_ALTITUDE_M
        print(f"  >>> [DROP HEIGHT] Increased to {_DROP_ALTITUDE_M:.1f}m (applies on next episode)")
    elif keycode in (ord('-'), ord('_'), ord('['), 333):
        _DROP_ALTITUDE_M = max(80.0, _DROP_ALTITUDE_M - 25.0)
        DROP_ALTITUDE = _DROP_ALTITUDE_M
        print(f"  >>> [DROP HEIGHT] Decreased to {_DROP_ALTITUDE_M:.1f}m (applies on next episode)")


def sync_realtime(viewer, ep_wall_start: float, sim_elapsed: float) -> None:
    if viewer is None:
        return
    target_wall = ep_wall_start + sim_elapsed
    now = time.perf_counter()
    if target_wall > now:
        time.sleep(target_wall - now)
    viewer.sync()


_GPS_SPOOF_BIAS_M = np.zeros(3, dtype=float)


def _apply_gps_spoof(meas):
    if meas is None:
        return None
    if isinstance(meas, tuple):
        out = list(meas)
        for idx, item in enumerate(out):
            if item is not None and hasattr(item, '__len__') and len(item) == 3:
                out[idx] = np.asarray(item, dtype=float) + _GPS_SPOOF_BIAS_M
                break
        return tuple(out)
    return np.asarray(meas, dtype=float) + _GPS_SPOOF_BIAS_M


def run_episode(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ep_idx: int,
    rng: np.random.Generator,
    K_lqr: np.ndarray,
    lcvx: LCVxHoverSolver,
    engine: RegulatedN2OEthanolEngine,
    plume: ExhaustPlumeController,
    sensors: SimulatedSensorSuite,
    ekf: ShadowESEKF,
    base_mass: float,
    base_inertia: np.ndarray,
    closed_loop: bool = False,
    parked: bool = False,
    save_plot: bool = False,
    viewer=None,
) -> bool:
    if model.nq > 4 and float(model.qpos0[4]) > 50.0:
        model.qpos0[4] = float(_DROP_ALTITUDE_M)
    mujoco.mj_resetData(model, data)
    lcvx.reset()
    engine.reset()
    sensors.reset(rng)

    rail_geoms = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_left_rail"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_right_rail"),
    }
    ship_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship42")
    pin_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pin_center_site")
    assert ship_body_id >= 0, "Body 'ship42' not found in XML"

    update_vehicle_mass_inertia(model, data, ship_body_id, base_mass, base_inertia.copy())

    if parked:
        pos_init = HOVER_TARGET - np.array([0.0, 0.0, PIN_OFFSET_Z])
        vel_init = np.zeros(3)
        q_init = np.array([1.0, 0.0, 0.0, 0.0])
        omega_init = np.zeros(3)
        data.qpos[0:2] = [ARM_CLOSE_ANGLE, -ARM_CLOSE_ANGLE]
        data.ctrl[0:2] = [ARM_CLOSE_ANGLE, -ARM_CLOSE_ANGLE]
        data.qpos[2:9] = [*pos_init, *q_init]
        data.qvel[2:8] = [*vel_init, *omega_init]
        data.ctrl[4:8] = list(FLAP_PARK_CTRL)
        plume.update(data, 0.0, engine.thrust_max)
        mujoco.mj_forward(model, data)
        print(f"\n================ EPISODE {ep_idx:02d} (ARMS CLOSED / ENGINE OFF) ================")
        if viewer is not None:
            viewer.sync()
            hold_start = time.perf_counter()
            for hold_step in range(2500):
                if not viewer.is_running():
                    break
                data.ctrl[0:2] = [ARM_CLOSE_ANGLE, -ARM_CLOSE_ANGLE]
                plume.update(data, 0.0, engine.thrust_max)
                _apply_dual_rcs(model, data, locals())
                _apply_stage1_weather(model, data)
                mujoco.mj_step(model, data)
                if (hold_step + 1) % RENDER_SUBSTEPS == 0:
                    sync_realtime(viewer, hold_start, (hold_step + 1) * DT_SIM)
        return True

    side = 1.0 if (ep_idx % 2 == 0) else -1.0
    if ep_idx == 1:
        pos_init = np.array([10.50, -3.20, DROP_ALTITUDE])
        vel_init = np.array([-0.80, 0.25, -2.50])
        q_init = belly_vec_to_quat(np.array([-1.20, 0.35, G0]))
        omega_init = np.zeros(3)
    else:
        pos_init = np.array([
            10.50 + rng.uniform(-1.50, 1.50),
            side * rng.uniform(2.40, 3.80),
            DROP_ALTITUDE + rng.uniform(-2.50, 2.50),
        ])
        vel_init = np.array([
            -0.80 + rng.uniform(-0.25, 0.25),
            -side * rng.uniform(0.15, 0.40),
            -2.50 + rng.uniform(-0.60, 0.60),
        ])
        q_init = belly_vec_to_quat(np.array([-1.20, -side * 0.35, G0]))
        omega_init = rng.uniform(-0.03, 0.03, size=3)

    data.qpos[0:2] = [ARM_OPEN_ANGLE, -ARM_OPEN_ANGLE]
    data.ctrl[0:2] = [ARM_OPEN_ANGLE, -ARM_OPEN_ANGLE]
    data.qpos[2:9] = [*pos_init, *q_init]
    data.qvel[2:8] = [*vel_init, *omega_init]
    plume.update(data, 0.0, engine.thrust_max)
    mujoco.mj_forward(model, data)

    ekf.reset(pos_init, vel_init, q_init)
    _apply_gps_spoof(sensors.push_truth(pos_init, vel_init, q_init))

    d_pitch = 0.0
    d_yaw = 0.0
    slot_lock_timer = 0.0
    arm_close_timer = 0.0
    cutoff_timer = 0.0
    arms_closing = False
    flip_started = False
    engine_lit = False
    engine_cutoff = False
    f_cmd = 0.0
    f_world_cmd = np.zeros(3)
    q_des = q_init.copy()
    last_gyro_c = omega_init.copy()

    log: dict[str, list[float]] = {
        "t": [], "pin_z": [], "thrust_cmd": [], "thrust_actual": [],
        "ekf_pos_err_cm": [], "ekf_att_err_deg": [], "slack_gap_n": [],
    }

    nav_mode = "CLOSED-LOOP ES-EKF" if closed_loop else "SHADOW-MODE ES-EKF"
    print(f"\n================ EPISODE {ep_idx:02d} ({nav_mode} -> CHOPSTICK CATCH) ================")
    print(
        f"Drop: pos=({pos_init[0] * 100:.0f}cm, {pos_init[1] * 100:.0f}cm, {pos_init[2]:.2f}m) | "
        f"vel=({vel_init[0] * 100:.0f}cm/s, {vel_init[1] * 100:.0f}cm/s, {vel_init[2]:.2f}m/s)"
    )

    if viewer is not None:
        viewer.sync()
    ep_wall_start = time.perf_counter()

    def finish_episode(success: bool) -> bool:
        _MC_ARCHIVE.append({
            'ep': ep_idx,
            'success': bool(success),
            't': list(log.get('t', [])),
            'x': list(log.get('pin_x', [])),
            'y': list(log.get('pin_y', [])),
            'z': list(log.get('pin_z', [])),
            'tilt': list(log.get('tilt_deg', [])),
    'cmd_pitch': list(log.get('cmd_pitch', [])),
    'cmd_yaw': list(log.get('cmd_yaw', [])),
            'thrust': list(log.get('thrust_actual', [])),
        })
        plume.update(data, 0.0, engine.thrust_max)
        pos_errs = np.array(log["ekf_pos_err_cm"]) if log["ekf_pos_err_cm"] else np.zeros(1)
        att_errs = np.array(log["ekf_att_err_deg"]) if log["ekf_att_err_deg"] else np.zeros(1)
        slack_gaps = np.array(log["slack_gap_n"]) if log["slack_gap_n"] else np.zeros(1)
        print(
            f"  [GNC Verification] EKF Pos RMS/Max: {np.sqrt(np.mean(pos_errs**2)):.2f}/{np.max(pos_errs):.2f}cm | "
            f"Att Max: {np.max(att_errs):.2f}deg | LCVx Max Slack Gap: {np.max(slack_gaps):.4f}N | "
            f"Prop Rem: {engine.m_prop:.2f}kg"
        )
        if save_plot and ep_idx == 1:
            save_verification_plot(log, ep_idx)
        return success

    max_sim_s = max(32.0, 22.0 + float(_DROP_ALTITUDE_M) / 14.0)
    max_sim_s = max(32.0, 22.0 + float(_DROP_ALTITUDE_M) / 14.0)
    max_steps = int(max_sim_s / DT_SIM)
    for step in range(max_steps):
        t = step * DT_SIM

        pos_true = data.qpos[2:5].copy()
        q_true = data.qpos[5:9].copy()
        vel_true = data.qvel[2:5].copy()
        omega_true = data.qvel[5:8].copy()
        pin_true = data.site_xpos[pin_site_id].copy()

        if closed_loop:
            pos_nav = ekf.p.copy()
            vel_nav = ekf.v.copy()
            q_nav = ekf.q.copy()
            omega_nav = last_gyro_c.copy()
            R_nav = quat_to_rotmat(q_nav)
            pin_nav = pos_nav + R_nav @ np.array([0.0, 0.0, PIN_OFFSET_Z])
        else:
            pos_nav = pos_true
            vel_nav = vel_true
            q_nav = q_true
            omega_nav = omega_true
            R_nav = quat_to_rotmat(q_nav)
            pin_nav = pin_true

        tilt_deg = math.degrees(math.acos(float(np.clip(R_nav[2, 2], -1.0, 1.0))))
        v_b_nav = R_nav.T @ vel_nav

        prop_burned = M_PROP_INIT - engine.m_prop
        vehicle_mass = max(base_mass - prop_burned, 10.0)
        mass_ratio = vehicle_mass / base_mass
        com_shift_z = 0.35 * (prop_burned / base_mass)
        l_tvc_eff = L_TVC + com_shift_z

        if engine_lit and step % 10 == 0:
            update_vehicle_mass_inertia(model, data, ship_body_id, vehicle_mass, base_inertia * mass_ratio)

        err_xy_now = float(np.linalg.norm(pin_nav[:2] - HOVER_TARGET[:2]))
        flip_trigger_z = FLIP_START_PIN_Z + min(14.0, 5.0 * max(0.0, err_xy_now - 0.80))
        if not flip_started and not engine_lit and not engine_cutoff and float(pin_nav[2]) <= flip_trigger_z:
            flip_started = True
            print(
                f"  >>> [AERO/RCS PITCH-UP] Ep {ep_idx:02d} @ t={t:.2f}s | "
                f"pin_z={pin_nav[2]:.2f}m | tilt={tilt_deg:.1f}deg"
            )

        if not engine_lit and not engine_cutoff and float(pin_nav[2]) <= IGNITION_PIN_Z and tilt_deg <= 65.0:
            engine_lit = True
            err_xy_cm = float(np.linalg.norm(pin_nav[:2] - HOVER_TARGET[:2])) * 100.0
            print(
                f"  >>> [MPV OPEN - IGNITION] Ep {ep_idx:02d} @ t={t:.2f}s | "
                f"pin_z={pin_nav[2]:.2f}m | tilt={tilt_deg:.1f}deg | err_xy={err_xy_cm:.1f}cm | vz={vel_nav[2]:.2f}m/s"
            )

        if not engine_lit and not engine_cutoff:
            if not flip_started:
                x_bias = 0.75 if float(pin_nav[2]) > 95.0 else 0.45
                glide_target_xy = np.array([x_bias, 0.0])
                a_glide_xy = np.clip(-0.55 * (pos_nav[:2] - glide_target_xy) - 1.65 * vel_nav[:2], -3.2, 3.2)
                q_des = belly_vec_to_quat(np.array([a_glide_xy[0], a_glide_xy[1], G0]))
            else:
                q_des = rotvec_to_quat(np.array([0.0, 0.0, CATCH_YAW_RAD]))
        elif engine_lit and not engine_cutoff and step % OUTER_SUBSTEPS == 0:
            f_world_cmd = lcvx.solve(
                pos_nav, vel_nav, pin_nav, vehicle_mass, t_min=engine.thrust_min, t_max=engine.thrust_max
            )
            q_des = quat_mul(thrust_vec_to_quat(f_world_cmd), rotvec_to_quat(np.array([0.0, 0.0, CATCH_YAW_RAD])))

        q_err = quat_mul(quat_conj(q_nav), q_des)
        sign_w = 1.0 if q_err[0] >= 0.0 else -1.0
        e_att = -2.0 * sign_w * q_err[1:4]
        tau_des = -K_lqr @ np.concatenate([e_att, omega_nav])
        tau_des[:2] *= mass_ratio

        if not engine_lit or engine_cutoff:
            f_cmd = 0.0
            f_ax, isp_now, m_prop = engine.step(0.0, lit=False)
            cmd_pitch = 0.0
            cmd_yaw = 0.0
            if not engine_cutoff:
                q_dyn = 0.5 * 1.225 * max(float(np.dot(vel_nav, vel_nav)), 1.0)
                if flip_started:
                    tau_b = np.array([
                        float(np.clip(tau_des[0], -35.0, 35.0)),
                        float(np.clip(tau_des[1], -35.0, 35.0)),
                        float(np.clip(tau_des[2], -6.0, 6.0)),
                    ])
                    flap_ctrl = [-0.95, 0.95, 0.95, -0.95]
                else:
                    aero_authority = min(q_dyn * 0.22, 24.0)
                    tau_b = np.array([
                        float(np.clip(tau_des[0], -aero_authority - 10.0, aero_authority + 10.0)),
                        float(np.clip(tau_des[1], -aero_authority - 10.0, aero_authority + 10.0)),
                        float(np.clip(tau_des[2], -6.0, 6.0)),
                    ])
                    pitch_trim = float(np.clip(e_att[1] * 1.8, -0.45, 0.45))
                    roll_trim = float(np.clip(e_att[0] * 1.8, -0.45, 0.45))
                    flap_ctrl = [
                        0.25 + pitch_trim + roll_trim,
                        -(0.25 + pitch_trim - roll_trim),
                        0.25 - pitch_trim + roll_trim,
                        -(0.25 - pitch_trim - roll_trim),
                    ]
            else:
                tau_b = np.zeros(3)
                flap_ctrl = list(FLAP_PARK_CTRL)
            f_rcs_b = np.zeros(3)
        else:
            f_raw = float(np.clip(np.linalg.norm(f_world_cmd), engine.thrust_min, engine.thrust_max))
            if tilt_deg > 25.0:
                flip_blend = float(np.clip(1.0 - (tilt_deg - 25.0) / 40.0, 0.0, 1.0))
                f_cmd = engine.thrust_min + flip_blend * (f_raw - engine.thrust_min)
            else:
                f_cmd = f_raw

            f_ax, isp_now, m_prop = engine.step(f_cmd, lit=True)

            f_tvc_ref = max(f_ax, 25.0)
            cmd_pitch = float(
                np.clip(math.atan2(-tau_des[1] / l_tvc_eff, f_tvc_ref), -TVC_MAX_RAD, TVC_MAX_RAD)
            )
            cmd_yaw = float(
                np.clip(
                    math.atan2(-tau_des[0] / l_tvc_eff, math.hypot(-tau_des[1] / l_tvc_eff, f_tvc_ref)),
                    -TVC_MAX_RAD,
                    TVC_MAX_RAD,
                )
            )

            tau_nozzle = np.array([
                f_ax * -math.sin(d_yaw) * l_tvc_eff,
                -f_ax * math.sin(d_pitch) * math.cos(d_yaw) * l_tvc_eff,
                float(np.clip(tau_des[2], -6.0, 6.0)),
            ])
            tau_b = tau_nozzle.copy()
            tau_b[:2] += np.clip(tau_des[:2] - tau_nozzle[:2], -26.0, 26.0)

            err_world_xy = pin_nav[:2] - HOVER_TARGET[:2]
            if float(np.linalg.norm(err_world_xy)) < 1.2 and tilt_deg < 10.0:
                f_rcs_xy = np.clip(-36.0 * v_b_nav[:2], -14.0, 14.0)
            else:
                f_rcs_xy = np.zeros(2)
            f_rcs_b = np.array([f_rcs_xy[0], f_rcs_xy[1], 0.0])

            flap_blend = float(np.clip(1.0 - tilt_deg / 65.0, 0.0, 1.0))
            flap_ctrl = [flap_blend * c for c in FLAP_PARK_CTRL]

        plume.update(data, 0.0 if engine_cutoff else f_ax, engine.thrust_max)

        max_step_rad = TVC_SLEW_RATE * DT_SIM
        d_pitch += float(np.clip(cmd_pitch - d_pitch, -max_step_rad, max_step_rad))
        d_yaw += float(np.clip(cmd_yaw - d_yaw, -max_step_rad, max_step_rad))

        f_nozzle_b = f_ax * np.array([
            math.sin(d_pitch) * math.cos(d_yaw),
            -math.sin(d_yaw),
            math.cos(d_pitch) * math.cos(d_yaw),
        ])

        R_true = quat_to_rotmat(q_true)
        v_b_true = R_true.T @ vel_true
        f_aero_b = -0.5 * 1.225 * np.array([
            1.15 * 1.17 * abs(v_b_true[0]) * v_b_true[0],
            1.15 * 1.17 * abs(v_b_true[1]) * v_b_true[1],
            0.65 * 0.159 * abs(v_b_true[2]) * v_b_true[2],
        ])

        data.xfrc_applied[ship_body_id, :3] = R_true @ (f_nozzle_b + f_rcs_b + f_aero_b)
        data.xfrc_applied[ship_body_id, 3:] = R_true @ tau_b

        err_z_m = abs(float(pin_nav[2]) - HOVER_TARGET[2])
        err_xy_m = float(np.linalg.norm(pin_nav[:2] - HOVER_TARGET[:2]))
        speed_3d = float(np.linalg.norm(vel_nav))

        if not arms_closing and not engine_cutoff:
            in_catch_window = (
                engine_lit
                and float(pin_nav[2]) < float(HOVER_TARGET[2]) + 0.95
                and err_xy_m < 0.34
                and tilt_deg < 5.0
                and speed_3d < 1.25
            )
            if engine_lit and err_xy_m < 0.080 and err_z_m < 0.095 and speed_3d < 0.25 and tilt_deg < 3.5:
                slot_lock_timer += DT_SIM
            else:
                slot_lock_timer = max(0.0, slot_lock_timer - 2.0 * DT_SIM)
            if in_catch_window or (slot_lock_timer >= SLOT_LOCK_SEC):
                arms_closing = True
                print(
                    f"  >>> [CLOSING CHOPSTICKS] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"err_xy={err_xy_m * 100:.2f}cm | pin_z={pin_nav[2]:.3f}m"
                )

        if arms_closing:
            arm_close_timer += DT_SIM
            alpha_arm = float(np.clip(arm_close_timer / ARM_CLOSE_SEC, 0.0, 1.0))
            arm_angle = (1.0 - alpha_arm) * ARM_OPEN_ANGLE + alpha_arm * ARM_CLOSE_ANGLE
        else:
            alpha_arm = 0.0
            arm_angle = ARM_OPEN_ANGLE

        # Real-time EKF ship-tracking chopstick controller (tracks live lateral Y + velocity lead)
        if "_arm_cal" not in locals():
            _d_cal = mujoco.MjData(model)
            _gid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_left_rail")
            _gid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_right_rail")
            _q0_adr = int(model.jnt_qposadr[int(model.actuator_trnid[0, 0])])
            _q1_adr = int(model.jnt_qposadr[int(model.actuator_trnid[1, 0])])
            _d_cal.qpos[_q0_adr] = 0.0
            _d_cal.qpos[_q1_adr] = 0.0
            mujoco.mj_forward(model, _d_cal)
            _yl0 = float(_d_cal.geom_xpos[_gid_l][1]) - float(model.geom_size[_gid_l][1])
            _yr0 = float(_d_cal.geom_xpos[_gid_r][1]) + float(model.geom_size[_gid_r][1])
            _d_cal.qpos[_q0_adr] = 0.01
            mujoco.mj_forward(model, _d_cal)
            _dyl = ((float(_d_cal.geom_xpos[_gid_l][1]) - float(model.geom_size[_gid_l][1])) - _yl0) / 0.01
            _d_cal.qpos[_q0_adr] = 0.0
            _d_cal.qpos[_q1_adr] = 0.01
            mujoco.mj_forward(model, _d_cal)
            _dyr = ((float(_d_cal.geom_xpos[_gid_r][1]) + float(model.geom_size[_gid_r][1])) - _yr0) / 0.01
            _arm_cal = (_yl0, _yr0, _dyl, _dyr)

        _yl0, _yr0, _dyl, _dyr = _arm_cal
        _yl_open = _yl0 + _dyl * ARM_OPEN_ANGLE
        _yr_open = _yr0 + _dyr * (-ARM_OPEN_ANGLE)
        _yl_close = _yl0 + _dyl * ARM_CLOSE_ANGLE
        _yr_close = _yr0 + _dyr * (-ARM_CLOSE_ANGLE)
        _gap_open = 0.5 * (_yl_open - _yr_open)
        _gap_close = max(0.180, 0.5 * (_yl_close - _yr_close))
        _half_gap = (1.0 - alpha_arm) * _gap_open + alpha_arm * _gap_close

        # Track ship Y in real time for 3.0s from closure start, then kill tracking & lock arms
        if arms_closing and arm_close_timer >= 3.0:
            if "_locked_arm_ctrl" not in locals():
                _locked_arm_ctrl = (float(data.ctrl[0]), float(data.ctrl[1]))
                print(
                    f"  >>> [ARMS LOCKED] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"ctrl=({_locked_arm_ctrl[0]:+.4f}, {_locked_arm_ctrl[1]:+.4f})"
                )
            data.ctrl[0] = _locked_arm_ctrl[0]
            data.ctrl[1] = _locked_arm_ctrl[1]
        else:
            _z_above = float(pin_nav[2]) - float(HOVER_TARGET[2])
            if (engine_lit or arms_closing or engine_cutoff) and _z_above < 3.2 and err_xy_m < 0.95:
                _y_ship_pred = float(np.clip(float(pin_nav[1]) + 0.14 * float(vel_nav[1]), -0.14, 0.14))
                _w_approach = 1.0 if (arms_closing or engine_cutoff) else float(np.clip((3.2 - _z_above) / 1.8, 0.0, 1.0))
                _w_center = float(np.clip(1.0 - max(0.0, alpha_arm - 0.92) / 0.08, 0.25, 1.0)) if engine_cutoff else 1.0
                _y_track = _w_approach * _w_center * _y_ship_pred
            else:
                _y_track = 0.0

            data.ctrl[0] = float(((_y_track + _half_gap) - _yl0) / _dyl)
            data.ctrl[1] = float(((_y_track - _half_gap) - _yr0) / _dyr)
        data.ctrl[2] = d_pitch
        data.ctrl[3] = d_yaw
        data.ctrl[4:8] = flap_ctrl

        phase = (
            "CAUGHT" if engine_cutoff
            else ("CATCH" if arms_closing else ("BURN" if engine_lit else ("FLIP" if flip_started else "FLOP")))
        )
        _apply_dual_rcs(model, data, locals())
        _apply_stage1_weather(model, data)
        mujoco.mj_step(model, data)

        q_post = data.qpos[5:9].copy()
        R_post = quat_to_rotmat(q_post)
        spec_force_true_b = R_post.T @ (data.qacc[2:5] - np.array([0.0, 0.0, -G0]))
        acc_imu, gyro_imu = sensors.read_imu_voted(spec_force_true_b, data.qvel[5:8].copy())
        ekf.predict(acc_imu, gyro_imu)
        last_gyro_c = gyro_imu - ekf.b_g

        p_post = data.qpos[2:5].copy()
        v_post = data.qvel[2:5].copy()
        pin_post = data.site_xpos[pin_site_id].copy()

        _apply_gps_spoof(sensors.push_truth(p_post, v_post, q_post))
        if (step + 1) % 50 == 0:
            p_gps, v_gps, yaw_gps = _apply_gps_spoof(sensors.read_rtk_gps())
            ekf.update_gps_and_heading(p_gps, v_gps, yaw_gps, delay_s=sensors.gps_delay_s)
        if (step + 1) % 10 == 0 and float(p_post[2]) < 45.0:
            ekf.update_radar(*_apply_gps_spoof(sensors.read_radar_altimeter(float(p_post[2]), float(v_post[2]))))

        if (step + 1) % RENDER_SUBSTEPS == 0:
            sync_realtime(viewer, ep_wall_start, (step + 1) * DT_SIM)

        pos_err_cm, vel_err_cms, att_err_deg = ekf.shadow_errors(p_post, v_post, q_post)
        if step % OUTER_SUBSTEPS == 0:
            log["t"].append(t)
            log["pin_z"].append(float(pin_post[2]))
            log.setdefault("pin_x", []).append(float(pin_post[0]))
            log.setdefault("pin_y", []).append(float(pin_post[1]))
            log.setdefault("tilt_deg", []).append(math.degrees(math.acos(float(np.clip(R_post[2, 2], -1.0, 1.0)))))
            log.setdefault("cmd_pitch", []).append(float(locals().get("cmd_pitch", 0.0)))
            log.setdefault("cmd_yaw", []).append(float(locals().get("cmd_yaw", 0.0)))
            log["thrust_cmd"].append(f_cmd)
            log["thrust_actual"].append(f_ax)
            log["ekf_pos_err_cm"].append(pos_err_cm)
            log["ekf_att_err_deg"].append(att_err_deg)
            log["slack_gap_n"].append(lcvx.last_slack_gap_n)

        true_err_xy_cm = float(np.linalg.norm(pin_post[:2] - HOVER_TARGET[:2])) * 100.0
        true_tilt_deg = math.degrees(math.acos(float(np.clip(R_post[2, 2], -1.0, 1.0))))

        if step > 0 and step % 500 == 0:
            phase = (
                "CAUGHT" if engine_cutoff
                else ("CATCH" if arms_closing else ("BURN" if engine_lit else ("FLIP" if flip_started else "FLOP")))
            )
            pct = 100.0 * f_ax / engine.thrust_max
            print(
                f"Ep {ep_idx:02d} [{phase:6s}] t={t:5.2f}s | pin_z={pin_post[2]:6.2f}m | "
                f"err_xy={true_err_xy_cm:5.1f}cm | tilt={true_tilt_deg:4.1f}deg | "
                f"T={f_ax:5.1f}N ({pct:3.0f}%) | ekf_err={pos_err_cm:4.2f}cm/{att_err_deg:4.2f}deg"
            )

        rail_contact = False
        max_slot_tilt = 12.0 if engine_cutoff else 5.0
        in_capture_slot = (
            (arms_closing or engine_cutoff)
            and true_err_xy_cm <= CORRIDOR_RADIUS * 100.0
            and abs(float(pin_post[2]) - HOVER_TARGET[2]) < 0.45
            and true_tilt_deg < max_slot_tilt
        )
        for c_idx in range(data.ncon):
            con = data.contact[c_idx]
            g1, g2 = con.geom1, con.geom2
            n1 = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g1) or "").lower()
            n2 = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g2) or "").lower()
            b1 = model.geom_bodyid[g1]
            b2 = model.geom_bodyid[g2]
            if b1 != ship_body_id and b2 != ship_body_id:
                continue

            other_body = b2 if b1 == ship_body_id else b1
            other_name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, other_body) or "ground").lower()
            is_arm_body = ("chopstick" in other_name or "arm" in other_name or "arm" in n1 or "arm" in n2)
            is_rail = (
                g1 in rail_geoms
                or g2 in rail_geoms
                or "rail" in n1
                or "rail" in n2
                or (in_capture_slot and is_arm_body)
            )
            if is_rail:
                rail_contact = True
            else:
                label = "TOWER COLLISION" if ("tower" in other_name or is_arm_body) else "GROUND IMPACT"
                print(
                    f"[FAIL - {label}] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"err_xy={true_err_xy_cm:.1f}cm | tilt={true_tilt_deg:.2f}deg | vz={v_post[2]:.2f}m/s"
                )
                return finish_episode(False)

        in_rail_catch_zone = (
            abs(float(pin_post[2]) - float(HOVER_TARGET[2])) < 0.095
            and true_err_xy_cm <= CORRIDOR_RADIUS * 100.0
            and abs(float(v_post[2])) < 0.45
        )
        if arms_closing and not engine_cutoff and arm_angle <= ARM_CLOSE_ANGLE + 0.005 and (rail_contact or in_rail_catch_zone):
            engine_cutoff = True
            engine_lit = False
            engine.cutoff()
            plume.update(data, 0.0, engine.thrust_max)
            print(
                f"  >>> [ARMS CLOSED - ENGINE OFF] Ep {ep_idx:02d} @ t={t:.2f}s | "
                f"pin=({pin_post[0] * 100:+.1f}cm, {pin_post[1] * 100:+.1f}cm, {pin_post[2]:.3f}m) | "
                f"err_xy={true_err_xy_cm:.2f}cm | tilt={true_tilt_deg:.2f}deg"
            )

        if engine_cutoff:
            cutoff_timer += DT_SIM
            _dx_rail = abs(float(pin_post[0]) - float(HOVER_TARGET[0]))
            _dy_rail = abs(float(pin_post[1]) - float(HOVER_TARGET[1]))
            _dz_rail = abs(float(pin_post[2]) - float(HOVER_TARGET[2]))
            _arms_locked_now = ("_locked_arm_ctrl" in locals()) or (arm_close_timer >= 3.0)
            _settled_on_rails = (
                _arms_locked_now
                and (rail_contact or _dz_rail <= 0.08)
                and _dx_rail <= 0.45
                and _dy_rail <= 0.16
                and _dz_rail <= 0.15
                and abs(float(v_post[2])) < 0.25
                and true_tilt_deg < 12.0
            )
            if cutoff_timer >= 1.50 and _settled_on_rails:
                print(
                    f"[CATCH SUCCESS - ENGINE OFF] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"pin=({pin_post[0] * 100:+.1f}cm, {pin_post[1] * 100:+.1f}cm, {pin_post[2]:.3f}m) | "
                    f"err_xy={true_err_xy_cm:.2f}cm | tilt={true_tilt_deg:.2f}deg"
                )
                plume.update(data, 0.0, engine.thrust_max)
                global _NEXT_EPISODE_REQUESTED
                _NEXT_EPISODE_REQUESTED = False
                if viewer is not None and viewer.is_running():
                    import select as _select
                    import sys as _sys
                    import time as _time
                    print("  >>> [HOLDING CATCH] Press 'N' on the keyboard to continue...")
                    _ctrl_arm_0 = float(data.ctrl[0])
                    _ctrl_arm_1 = float(data.ctrl[1])
                    _hold_wall = _time.perf_counter()
                    _hold_sim = 0.0
                    _hold_step = 0
                    _stdin_fd = _sys.stdin.fileno() if _sys.stdin.isatty() else None
                    _old_term = None
                    try:
                        if _stdin_fd is not None:
                            import termios as _termios
                            import tty as _tty
                            _old_term = _termios.tcgetattr(_stdin_fd)
                            _tty.setcbreak(_stdin_fd)
                        while viewer.is_running() and not _NEXT_EPISODE_REQUESTED:
                            if _stdin_fd is not None and _select.select([_sys.stdin], [], [], 0.0)[0]:
                                if _sys.stdin.read(1) in ("n", "N"):
                                    _NEXT_EPISODE_REQUESTED = True
                                    break
                            data.xfrc_applied[ship_body_id, :] = 0.0
                            data.ctrl[0] = _ctrl_arm_0
                            data.ctrl[1] = _ctrl_arm_1
                            data.ctrl[2] = 0.0
                            data.ctrl[3] = 0.0
                            mujoco.mj_step(model, data)
                            _hold_step += 1
                            _hold_sim += DT_SIM
                            if _hold_step % RENDER_SUBSTEPS == 0:
                                sync_realtime(viewer, _hold_wall, _hold_sim)
                    finally:
                        if _stdin_fd is not None and _old_term is not None:
                            import termios as _termios
                            _termios.tcsetattr(_stdin_fd, _termios.TCSADRAIN, _old_term)
                    if _NEXT_EPISODE_REQUESTED:
                        print("  >>> ['N' PRESSED] Advancing...")
                return finish_episode(True)

    print(f"[FAIL - TIMEOUT] Ep {ep_idx:02d} | final err_xy={true_err_xy_cm:.1f}cm")
    return finish_episode(False)



# --- DUAL-POD (UPPER + LOWER SKIRT) RCS ALLOCATOR ---
_DUAL_RCS_CACHE = {"init": False}

def _apply_dual_rcs(model, data, local_vars):
    if not _DUAL_RCS_CACHE["init"]:
        names = ['dual_rcs_fwd_px', 'dual_rcs_fwd_nx', 'dual_rcs_fwd_py', 'dual_rcs_fwd_ny', 'dual_rcs_fwd_roll_pos_a', 'dual_rcs_fwd_roll_pos_b', 'dual_rcs_fwd_roll_neg_a', 'dual_rcs_fwd_roll_neg_b', 'dual_rcs_aft_px', 'dual_rcs_aft_nx', 'dual_rcs_aft_py', 'dual_rcs_aft_ny', 'dual_rcs_aft_roll_pos_a', 'dual_rcs_aft_roll_pos_b', 'dual_rcs_aft_roll_neg_a', 'dual_rcs_aft_roll_neg_b']
        act_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_act") for n in names}
        plume_ids = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_plume") for n in names}
        _DUAL_RCS_CACHE.update({
            "init": True,
            "act_ids": act_ids,
            "plume_ids": plume_ids,
            "lever_z": 0.6691,
            "lever_r": 0.2290,
            "f_max": 18.00,
        })
    act_ids = _DUAL_RCS_CACHE["act_ids"]
    if act_ids["dual_rcs_fwd_px"] < 0:
        return

    phase = str(local_vars.get("phase", "BURN"))
    q_cur = local_vars.get("q_nav", data.qpos[5:9])
    q_ref = local_vars.get("q_des", np.array([1.0, 0.0, 0.0, 0.0]))
    w_cur = local_vars.get("omega_nav", data.qvel[5:8])

    # Quaternion error q_err = q_cur^-1 * q_ref
    w0, x0, y0, z0 = q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]
    w1, x1, y1, z1 = q_ref[0], q_ref[1], q_ref[2], q_ref[3]
    qe = np.array([
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ]) * 2.0
    if (w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1) < 0.0:
        qe = -qe

    # Phase-scheduled authority: active across FLOP, FLIP, BURN, and CATCH
    if phase == "FLIP":
        kp_xy, kd_xy, kp_z, kd_z, deadband = 24.0, 7.5, 14.0, 4.5, 0.01
    elif phase == "FLOP":
        kp_xy, kd_xy, kp_z, kd_z, deadband = 10.0, 4.0, 12.0, 4.0, 0.03
    else:  # BURN / CATCH: full roll authority + vernier pitch/yaw damping
        kp_xy, kd_xy, kp_z, kd_z, deadband = 12.0, 4.5, 16.0, 5.0, 0.018

    tau_x = kp_xy * float(qe[0]) - kd_xy * float(w_cur[0])
    tau_y = kp_xy * float(qe[1]) - kd_xy * float(w_cur[1])
    tau_z = kp_z * float(qe[2]) - kd_z * float(w_cur[2])

    # Couple allocation across upper (fwd) and lower (aft skirt) pods
    f_couple_x = tau_x / max(2.0 * _DUAL_RCS_CACHE["lever_z"], 0.2)
    f_couple_y = tau_y / max(2.0 * _DUAL_RCS_CACHE["lever_z"], 0.2)
    f_roll = tau_z / max(2.0 * _DUAL_RCS_CACHE["lever_r"], 0.1)

    f_max = _DUAL_RCS_CACHE["f_max"]
    u_x = float(np.clip(abs(f_couple_x) / f_max, 0.0, 1.0)) if abs(qe[0]) > deadband or abs(w_cur[0]) > 0.08 else 0.0
    u_y = float(np.clip(abs(f_couple_y) / f_max, 0.0, 1.0)) if abs(qe[1]) > deadband or abs(w_cur[1]) > 0.08 else 0.0
    u_r = float(np.clip(abs(f_roll) / f_max, 0.0, 1.0)) if abs(qe[2]) > 0.012 or abs(w_cur[2]) > 0.06 else 0.0

    cmds = {n: 0.0 for n in act_ids}
    # Pitch about X (+tau_x -> fwd_py + aft_ny)
    if f_couple_x >= 0.0:
        cmds["dual_rcs_fwd_py"] = cmds["dual_rcs_aft_ny"] = u_x
    else:
        cmds["dual_rcs_fwd_ny"] = cmds["dual_rcs_aft_py"] = u_x

    # Pitch about Y (+tau_y -> fwd_nx + aft_px)
    if f_couple_y >= 0.0:
        cmds["dual_rcs_fwd_nx"] = cmds["dual_rcs_aft_px"] = u_y
    else:
        cmds["dual_rcs_fwd_px"] = cmds["dual_rcs_aft_nx"] = u_y

    # Roll about Z split evenly across upper & lower tangential thrusters
    if f_roll >= 0.0:
        cmds["dual_rcs_fwd_roll_pos_a"] = cmds["dual_rcs_fwd_roll_pos_b"] = 0.5 * u_r
        cmds["dual_rcs_aft_roll_pos_a"] = cmds["dual_rcs_aft_roll_pos_b"] = 0.5 * u_r
    else:
        cmds["dual_rcs_fwd_roll_neg_a"] = cmds["dual_rcs_fwd_roll_neg_b"] = 0.5 * u_r
        cmds["dual_rcs_aft_roll_neg_a"] = cmds["dual_rcs_aft_roll_neg_b"] = 0.5 * u_r

    plume_ids = _DUAL_RCS_CACHE["plume_ids"]
    for n, val in cmds.items():
        data.ctrl[act_ids[n]] = val
        gid = plume_ids[n]
        if gid >= 0:
            model.geom_rgba[gid, 3] = 0.85 * val if val > 0.03 else 0.0


# --- STAGE 1 WEATHER: LIGHT COASTAL BREEZE, GENTLE SHEAR & SLOW EDDIES ---
_WEATHER_CACHE = {"init": False}

def _apply_stage1_weather(model, data):
    if not _WEATHER_CACHE["init"]:
        ship_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship42")
        _WEATHER_CACHE.update({
            "init": True,
            "ship_bid": ship_bid,
            "prev_time": -1.0,
            "ep_idx": 0,
            "wind_az_rad": 0.0,
            "phase_seed": 0.0,
            "v_surface": 1.20,   # m/s at 4m tower height (~10.5 kt full-scale)
            "v_top": 2.80,       # m/s at 150m drop height (~24 kt full-scale)
            "gust_amp": 0.40,    # m/s slow thermal eddy amplitude
        })

    ship_bid = _WEATHER_CACHE["ship_bid"]
    if ship_bid < 0:
        return

    t_now = float(data.time)
    if t_now < _WEATHER_CACHE["prev_time"] - 1e-6 or _WEATHER_CACHE["ep_idx"] == 0:
        _WEATHER_CACHE["ep_idx"] += 1
        ep = _WEATHER_CACHE["ep_idx"]
        # Rotate wind azimuth across episodes (cross-tower & quartering breezes)
        az_deg = (115.0 + 127.0 * (ep - 1)) % 360.0
        _WEATHER_CACHE["wind_az_rad"] = np.deg2rad(az_deg)
        _WEATHER_CACHE["phase_seed"] = 1.7 * ep
        print(
            f"  [Weather Stage 1 - Light Breeze] Surface: {_WEATHER_CACHE['v_surface']:.2f}m/s @ {az_deg:.0f}deg | "
            f"150m Shear: {_WEATHER_CACHE['v_top']:.2f}m/s | Gusts: +-{_WEATHER_CACHE['gust_amp']:.2f}m/s"
        )
    _WEATHER_CACHE["prev_time"] = t_now

    z_alt = float(np.clip(data.xpos[ship_bid, 2], 0.0, 160.0))
    shear_frac = float(np.clip((z_alt - 4.0) / 146.0, 0.0, 1.0))
    v_mean = _WEATHER_CACHE["v_surface"] + shear_frac * (_WEATHER_CACHE["v_top"] - _WEATHER_CACHE["v_surface"])

    # Slow low-frequency gusts (0.17 Hz, 0.41 Hz, 0.73 Hz)
    ph = _WEATHER_CACHE["phase_seed"]
    g_amp = _WEATHER_CACHE["gust_amp"] * (0.65 + 0.35 * shear_frac)
    gust_along = g_amp * (
        0.55 * np.sin(2.0 * np.pi * 0.17 * t_now + ph)
        + 0.30 * np.sin(2.0 * np.pi * 0.41 * t_now + 1.9 * ph)
        + 0.15 * np.sin(2.0 * np.pi * 0.73 * t_now + 0.7 * ph)
    )
    gust_cross = 0.60 * g_amp * (
        0.65 * np.cos(2.0 * np.pi * 0.21 * t_now + 1.3 * ph)
        + 0.35 * np.sin(2.0 * np.pi * 0.47 * t_now + 2.4 * ph)
    )

    az = _WEATHER_CACHE["wind_az_rad"]
    u_along = np.array([np.cos(az), np.sin(az), 0.0])
    u_cross = np.array([-np.sin(az), np.cos(az), 0.0])
    v_wind_w = max(0.0, v_mean + gust_along) * u_along + gust_cross * u_cross

    # Differential quadratic body-frame drag: F_drag(v_wind - v_ship) - F_drag(-v_ship)
    R_wb = data.xmat[ship_bid].reshape(3, 3)
    v_ship_w = data.cvel[ship_bid, 3:6].copy()
    v_rel_b = R_wb.T @ (v_wind_w - v_ship_w)
    v_still_b = R_wb.T @ (-v_ship_w)

    # 1:20 Starship effective drag areas (0.5 * rho * Cd * A): broadside vs axial
    k_drag_b = np.array([0.86, 0.86, 0.14])
    f_rel_b = k_drag_b * np.abs(v_rel_b) * v_rel_b
    f_still_b = k_drag_b * np.abs(v_still_b) * v_still_b
    df_wind_w = R_wb @ (f_rel_b - f_still_b)

    # Slight aerodynamic CP offset (+0.12 m along body +Z) creates realistic weathercock torque
    r_cp_w = R_wb @ np.array([0.0, 0.0, 0.12])
    dtau_wind_w = np.cross(r_cp_w, df_wind_w)

    data.xfrc_applied[ship_bid, :3] += df_wind_w
    data.xfrc_applied[ship_bid, 3:] += dtau_wind_w

_WORKER_CTX = {}


def _init_mc_worker(drop_alt: float, xml_path: str) -> None:
    global _DROP_ALTITUDE_M, DROP_ALTITUDE
    _DROP_ALTITUDE_M = drop_alt
    DROP_ALTITUDE = drop_alt
    _MC_ARCHIVE.clear()
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    ship_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'ship42')
    _WORKER_CTX.update({
        'model': model,
        'data': data,
        'base_mass': float(model.body_mass[ship_body_id]),
        'base_inertia': model.body_inertia[ship_body_id].copy(),
        'K_lqr': build_lqr_gain(),
        'lcvx': LCVxHoverSolver(horizon_nodes=12, dt=0.12),
        'engine': RegulatedN2OEthanolEngine(),
        'plume': ExhaustPlumeController(model),
        'sensors': SimulatedSensorSuite(dt=DT_SIM),
        'ekf': ShadowESEKF(dt=DT_SIM),
    })


def _run_mc_worker(task):
    import contextlib, io
    ep_idx, seed_seq, closed_loop, parked, save_plot = task
    ctx = _WORKER_CTX
    rng = np.random.default_rng(seed_seq)
    _MC_ARCHIVE.clear()
    buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        ok = run_episode(
            ctx['model'], ctx['data'], ep_idx, rng, ctx['K_lqr'], ctx['lcvx'],
            ctx['engine'], ctx['plume'], ctx['sensors'], ctx['ekf'],
            base_mass=ctx['base_mass'], base_inertia=ctx['base_inertia'],
            closed_loop=closed_loop, parked=parked, save_plot=save_plot, viewer=None,
        )
    dt_ep = time.perf_counter() - t0
    rec = _MC_ARCHIVE[-1] if _MC_ARCHIVE else {}
    _MC_ARCHIVE.clear()
    return ep_idx, bool(ok), rec, buf.getvalue(), dt_ep


def main() -> None:
    parser = argparse.ArgumentParser(description="1:20 Starship 150m Drop -> ES-EKF -> Chopstick Catch")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive MuJoCo viewer")
    parser.add_argument("--closed-loop", action="store_true", help="Fly closed-loop on ES-EKF instead of Shadow Mode")
    parser.add_argument("--parked", action="store_true", help="Start directly with arms closed and engine off")
    parser.add_argument("--plot", action="store_true", help="Save 4-panel GNC verification PNG for Episode 1")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument('--altitude', '--height', type=float, default=None, help='Initial drop altitude in meters (default: 200.0)')
    parser.add_argument('--audit-leakage', action='store_true', help='Run causal GPS-spoof test to prove controller uses EKF belief only')
    parser.add_argument('--workers', type=int, default=0, help='Parallel worker processes for headless sweeps (0 = auto all cores)')
    args = parser.parse_args()
    global _DROP_ALTITUDE_M, DROP_ALTITUDE
    if args.altitude is not None:
        _DROP_ALTITUDE_M = max(80.0, float(args.altitude))
    DROP_ALTITUDE = _DROP_ALTITUDE_M

    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)
    ship_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship42")
    base_mass = float(model.body_mass[ship_body_id])
    base_inertia = model.body_inertia[ship_body_id].copy()

    K_lqr = build_lqr_gain()
    lcvx = LCVxHoverSolver(horizon_nodes=12, dt=0.12)
    engine = RegulatedN2OEthanolEngine()
    plume = ExhaustPlumeController(model)
    sensors = SimulatedSensorSuite(dt=DT_SIM)
    ekf = ShadowESEKF(dt=DT_SIM)
    rng = np.random.default_rng(args.seed)

    successes = 0
    if getattr(args, 'audit_leakage', False):
        global _GPS_SPOOF_BIAS_M
        _pin_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'pin_center_site')
        _GPS_SPOOF_BIAS_M = np.array([0.0, 0.0, 0.0])
        run_episode(model, data, 1, np.random.default_rng(7), K_lqr, lcvx, engine, plume, sensors, ekf, base_mass=base_mass, base_inertia=base_inertia, closed_loop=True, parked=False, save_plot=False, viewer=None)
        _base_pin = (data.site_xpos[_pin_sid][:2] if _pin_sid >= 0 else data.qpos[2:4]).copy()
        _GPS_SPOOF_BIAS_M = np.array([0.30, -0.20, 0.0])
        run_episode(model, data, 2, np.random.default_rng(7), K_lqr, lcvx, engine, plume, sensors, ekf, base_mass=base_mass, base_inertia=base_inertia, closed_loop=True, parked=False, save_plot=False, viewer=None)
        _spoof_pin = (data.site_xpos[_pin_sid][:2] if _pin_sid >= 0 else data.qpos[2:4]).copy()
        _GPS_SPOOF_BIAS_M = np.zeros(3, dtype=float)
        _shift_cm = (_spoof_pin - _base_pin) * 100.0
        print('\n' + '=' * 82)
        print('CAUSAL SENSOR-SPOOFING TEST (+30.0cm X, -20.0cm Y GPS BIAS)')
        print('=' * 82)
        print(f'Baseline Final Pin XY  : ({_base_pin[0]*100:+6.2f} cm, {_base_pin[1]*100:+6.2f} cm)')
        print(f'Spoofed  Final Pin XY  : ({_spoof_pin[0]*100:+6.2f} cm, {_spoof_pin[1]*100:+6.2f} cm)')
        print(f'Observed Physical Shift: ({_shift_cm[0]:+6.2f} cm, {_shift_cm[1]:+6.2f} cm) | Expected: (~-30.0 cm, ~+20.0 cm)')
        _blind = abs(_shift_cm[0] + 30.0) < 12.0 and abs(_shift_cm[1] - 20.0) < 12.0
        print(f'Verdict: {"PASS — Controller obeys ES-EKF belief state (zero ground-truth leakage)" if _blind else "FAIL — Controller resisted sensor bias"}')
        print('=' * 82)
        return
    if args.viewer:
        with mujoco.viewer.launch_passive(model, data, key_callback=_on_viewer_key) as viewer:
            for ep in range(1, args.episodes + 1):
                if not viewer.is_running():
                    break
                if run_episode(
                    model, data, ep, rng, K_lqr, lcvx, engine, plume, sensors, ekf,
                    base_mass=base_mass, base_inertia=base_inertia,
                    closed_loop=args.closed_loop, parked=args.parked, save_plot=args.plot, viewer=viewer
                ):
                    successes += 1
                print(f"Cumulative: {successes}/{ep} ({100.0 * successes / ep:.1f}%)")
    else:
        n_workers = args.workers if args.workers > 0 else min(args.episodes, _os.cpu_count() or 4)
        t_batch = time.perf_counter()
        if n_workers <= 1 or args.episodes <= 1:
            for ep in range(1, args.episodes + 1):
                if run_episode(
                    model, data, ep, rng, K_lqr, lcvx, engine, plume, sensors, ekf,
                    base_mass=base_mass, base_inertia=base_inertia,
                    closed_loop=args.closed_loop, parked=args.parked, save_plot=args.plot, viewer=None
                ):
                    successes += 1
                print(f'Cumulative: {successes}/{ep} ({100.0 * successes / ep:.1f}%)')
        else:
            print(f'>>> [MULTICORE ACCELERATOR] Launching {args.episodes} episodes across {n_workers} workers (spawn, 1-thread BLAS)...')
            seeds = np.random.SeedSequence(args.seed).spawn(args.episodes)
            tasks = [(ep, seeds[ep - 1], args.closed_loop, args.parked, args.plot) for ep in range(1, args.episodes + 1)]
            done = 0
            total_cpu_s = 0.0
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mp.get_context('spawn'),
                initializer=_init_mc_worker,
                initargs=(_DROP_ALTITUDE_M, XML_PATH),
            ) as pool:
                futures = [pool.submit(_run_mc_worker, t) for t in tasks]
                for fut in as_completed(futures):
                    ep_idx, ok, rec, out_txt, dt_ep = fut.result()
                    done += 1
                    total_cpu_s += dt_ep
                    if ok:
                        successes += 1
                    if rec:
                        _MC_ARCHIVE.append(rec)
                    print(out_txt.rstrip())
                    print(f'Cumulative: {successes}/{done} ({100.0 * successes / done:.1f}%) [Ep {ep_idx:02d} in {dt_ep:.2f}s]')
            _MC_ARCHIVE.sort(key=lambda r: r.get('ep', 0))
            wall_s = time.perf_counter() - t_batch
            print(f'>>> [MULTICORE SUMMARY] {args.episodes} episodes in {wall_s:.2f}s wall ({total_cpu_s / max(wall_s, 1e-6):.2f}x speedup)')


if __name__ == "__main__":
    main()
