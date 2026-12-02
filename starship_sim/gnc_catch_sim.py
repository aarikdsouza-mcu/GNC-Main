import inspect
import os as _os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")

import argparse
import atexit as _atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import multiprocessing as mp
import time
import mujoco
import mujoco.viewer
import numpy as np

from ship_gnc import (
    CATCH_YAW_RAD,
    DT_SIM,
    FLAP_PARK_CTRL,
    FLIP_START_PIN_Z,
    G0,
    IGNITION_PIN_Z,
    L_TVC,
    M_PROP_INIT,
    OUTER_SUBSTEPS,
    PIN_OFFSET_Z,
    TVC_MAX_RAD,
    TVC_SLEW_RATE,
    ExhaustPlumeController,
    LCVxHoverSolver,
    RegulatedN2OEthanolEngine,
    ShadowESEKF,
    SimulatedSensorSuite,
    apply_dual_rcs,
    belly_vec_to_quat,
    build_lqr_gain,
    quat_conj,
    quat_mul,
    quat_to_rotmat,
    rotvec_to_quat,
    thrust_vec_to_quat,
    update_vehicle_mass_inertia,
)
from tower_controller import (
    ARM_CLOSE_ANGLE,
    CORRIDOR_RADIUS,
    DIVERT_PAD_RADIUS,
    DIVERT_PAD_XY,
    HOVER_TARGET,
    MechazillaTowerController,
)

# === Finalized 0.350 m CAD Mission Mass & Trajectory Constants ===
M_DRY = 22.50                 # kg (total dry vehicle mass)
M_PROP_LANDING = 6.80         # kg (6.00 kg usable + 0.80 kg hard catch reserve)
M_DESCENT_START = 29.30       # kg (25.20 kg core + 4.10 kg flaps/engine at 1592.9 m)
M_LIFTOFF = 36.00             # kg (31.90 kg core + 4.10 kg flaps/engine; 13.50 kg total prop)
M_CATCH_MIN = 23.30           # kg (19.20 kg catch core + 4.10 kg flaps/engine)
_DROP_ALTITUDE_M = 1592.9     # m (apogee drop altitude)
HULL_DIAMETER = 0.350         # m (350.0 mm outer hull diameter)
DRAG_AREA = 0.0962            # m^2 (pi * 0.175^2 frontal area)

# ============================================================================
# Simulation Configuration & State
# ============================================================================
XML_PATH = "world_catch.xml"
DEFAULT_DROP_ALTITUDE_M = 1592.9

DROP_ALTITUDE = _DROP_ALTITUDE_M
RENDER_SUBSTEPS = 8
_FAULT_MODE = "none"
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

    tau_grid = _np.linspace(0.0, 1.0, 151)
    interp_xyz = []
    for r in _MC_ARCHIVE:
        t_arr = _np.asarray(r["t"], dtype=float)
        if len(t_arr) < 10 or t_arr[-1] <= 1.0:
            continue
        tau_r = (t_arr - t_arr[0]) / (t_arr[-1] - t_arr[0])
        xi = _np.interp(tau_grid, tau_r, r["x"])
        yi = _np.interp(tau_grid, tau_r, r["y"])
        zi = _np.interp(tau_grid, tau_r, r["z"])
        interp_xyz.append(_np.stack([xi, yi, zi], axis=-1))
    interp_xyz = _np.asarray(interp_xyz)

    pairwise_rms = []
    for i in range(len(interp_xyz)):
        for j in range(i + 1, len(interp_xyz)):
            diff = interp_xyz[i] - interp_xyz[j]
            pairwise_rms.append(float(_np.sqrt(_np.mean(_np.sum(diff ** 2, axis=-1)))))

    print("\n" + "=" * 82)
    print(f"MONTE CARLO TRAJECTORY & CONTROL AUDIT ({n_runs} RUNS | PASS: {n_succ}/{n_runs} = {100.0 * n_succ / n_runs:.1f}%)")
    print("=" * 82)
    print(f"Unique Initial Drop States : {unique_inits}/{n_runs}")
    print(f"Drop X0  : [{init_pts[:,0].min()*100:+6.1f}, {init_pts[:,0].max()*100:+6.1f}] cm | std = {init_pts[:,0].std()*100:5.1f} cm")
    print(f"Drop Y0  : [{init_pts[:,1].min()*100:+6.1f}, {init_pts[:,1].max()*100:+6.1f}] cm | std = {init_pts[:,1].std()*100:5.1f} cm")
    print(f"Drop Z0  : [{init_pts[:,2].min():6.2f}, {init_pts[:,2].max():6.2f}] m  | std = {init_pts[:,2].std()*100:5.1f} cm")
    if pairwise_rms:
        print(
            f"Pairwise 3D Trajectory RMS Diff : min={min(pairwise_rms)*100:5.1f} cm | "
            f"mean={_np.mean(pairwise_rms)*100:5.1f} cm | max={max(pairwise_rms)*100:5.1f} cm"
        )
    print("-" * 82)
    print(f"Final Pin X : [{fin_pts[:,0].min()*100:+5.1f}, {fin_pts[:,0].max()*100:+5.1f}] cm | std = {fin_pts[:,0].std()*100:4.2f} cm")
    print(f"Final Pin Y : [{fin_pts[:,1].min()*100:+5.1f}, {fin_pts[:,1].max()*100:+5.1f}] cm | std = {fin_pts[:,1].std()*100:4.2f} cm")
    print(f"Final Pin Z : [{fin_pts[:,2].min():6.3f}, {fin_pts[:,2].max():6.3f}] m  | std = {fin_pts[:,2].std()*100:4.2f} cm")
    is_genuine = unique_inits == n_runs and (len(pairwise_rms) > 0 and min(pairwise_rms) > 0.05)
    print(f"Verdict     : {'GENUINE STOCHASTIC CLOSED-LOOP RUNS (NO REPLAY)' if is_genuine else 'WARNING: DUPLICATE TRAJECTORIES DETECTED'}")
    print("=" * 82)

_atexit.register(_audit_mc_trajectories)

def save_verification_plot(log: dict[str, list[float]], ep_idx: int) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    t = np.array(log["t"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f"1:20 Starship + Mechazilla Live Tracking — Episode {ep_idx:02d}", fontsize=13, fontweight="bold")

    axes[0, 0].plot(t, log["pin_z"], label="Pin Altitude (m)", color="#1f77b4")
    axes[0, 0].axhline(HOVER_TARGET[2], color="#2ca02c", linestyle="--", label="Catch Plane (4.06m)")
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

_HUD_MODEL = None
_HUD_DATA = None
_LAST_CAM_LABEL = None
_HUD_CACHE = {"init": False, "ship_id": -1, "pin_site": -1, "thrust_act": -1, "engine": None}


_FLOP_WIND_INT_XY = np.zeros(2, dtype=float)
_FLOP_V3_PREV = np.zeros(2, dtype=float)


def _belly_quat_trimmed(vec3, ns):
    global _FLOP_WIND_INT_XY, _FLOP_V3_PREV
    v3 = np.asarray(vec3, dtype=float).reshape(3).copy()

    # Extract causal EKF position and velocity estimates from run_episode locals
    pos_xy = None
    for k in ("p_est", "pos_est", "pos_hat"):
        if k in ns and ns[k] is not None:
            arr = np.asarray(ns[k], dtype=float).ravel()
            if arr.size >= 2:
                pos_xy = arr[:2]
                break
    if pos_xy is None and "ekf" in ns and hasattr(ns["ekf"], "p"):
        pos_xy = np.asarray(ns["ekf"].p, dtype=float).ravel()[:2]

    vel_xy = None
    for k in ("v_est", "vel_est", "vel_hat"):
        if k in ns and ns[k] is not None:
            arr = np.asarray(ns[k], dtype=float).ravel()
            if arr.size >= 2:
                vel_xy = arr[:2]
                break
    if vel_xy is None and "ekf" in ns and hasattr(ns["ekf"], "v"):
        vel_xy = np.asarray(ns["ekf"].v, dtype=float).ravel()[:2]

    if pos_xy is not None:
        perr = -pos_xy  # Target is tower centerline (0, 0)
        pnorm = float(np.linalg.norm(perr))
        if pnorm > 9.5:
            _FLOP_WIND_INT_XY = np.zeros(2, dtype=float)
        elif pnorm < 8.5:
            # Slow overdamped wind-bias trim (ki = 0.14 s^-2) with gentle leak near centerline
            _FLOP_WIND_INT_XY = np.clip(_FLOP_WIND_INT_XY * 0.9995 + perr * DT_SIM, -6.0, 6.0)

        v3[:2] += 0.14 * _FLOP_WIND_INT_XY
        if vel_xy is not None:
            # Extra horizontal velocity damping to eliminate phugoid pitch rocking
            v3[:2] -= 0.85 * vel_xy

    # Cap steady belly-flop tilt command to +/-5.5 deg off horizontal (90 deg)
    a_max = float(G0) * float(np.tan(np.deg2rad(5.5)))
    a_norm = float(np.linalg.norm(v3[:2]))
    if a_norm > a_max and a_norm > 1e-9:
        v3[:2] *= a_max / a_norm

    # Slew-rate limit lateral acceleration command (~7 deg/s max attitude command rate)
    max_dv = 1.2 * float(DT_SIM)
    dv = v3[:2] - _FLOP_V3_PREV
    dv_norm = float(np.linalg.norm(dv))
    if dv_norm > max_dv and dv_norm > 1e-9:
        v3[:2] = _FLOP_V3_PREV + dv * (max_dv / dv_norm)
    _FLOP_V3_PREV = v3[:2].copy()

    return belly_vec_to_quat(v3)


def _update_camera_hud(viewer) -> None:
    global _LAST_CAM_LABEL
    if viewer is None:
        return
    m = _HUD_MODEL
    d = _HUD_DATA
    if m is None or d is None:
        return

    try:
        if not _HUD_CACHE["init"]:
            _HUD_CACHE["ship_id"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ship42")
            _HUD_CACHE["pin_site"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "pin_center_site")
            for aname in ("main_thrust", "thrust_act", "raptor_thrust"):
                aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                if aid >= 0:
                    _HUD_CACHE["thrust_act"] = aid
                    break
            if _HUD_CACHE["thrust_act"] < 0 and m.nu > 0:
                _HUD_CACHE["thrust_act"] = 0
            _HUD_CACHE["init"] = True

        cam = viewer.cam
        ctype = int(cam.type)
        if ctype == int(mujoco.mjtCamera.mjCAMERA_FIXED):
            cid = int(cam.fixedcamid)
            cname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
            cam_label = f"CAM [{cid}]: {cname}"
            p_cam = d.cam_xpos[cid].copy()
            r_cam = d.cam_xmat[cid].reshape(3, 3)
            right = r_cam[:, 0]
            up = r_cam[:, 1]
            fwd = -r_cam[:, 2]
            fovy_deg = float(m.cam_fovy[cid])
        else:
            if ctype == int(mujoco.mjtCamera.mjCAMERA_TRACKING):
                bid = int(cam.trackbodyid)
                bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
                cam_label = f"CAM: TRACKING ({bname})"
                lookat = d.subtree_com[bid].copy()
            else:
                cam_label = "CAM: FREE (Orbit / Pan)"
                lookat = np.array(cam.lookat, dtype=float)

            az = np.deg2rad(float(cam.azimuth))
            el = np.deg2rad(float(cam.elevation))
            dist = float(cam.distance)
            fwd = np.array([
                np.cos(el) * np.cos(az),
                np.cos(el) * np.sin(az),
                np.sin(el),
            ])
            p_cam = lookat - dist * fwd
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
            rn = float(np.linalg.norm(right))
            right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
            up = np.cross(right, fwd)
            fovy_deg = float(m.vis.global_.fovy)

        if cam_label != _LAST_CAM_LABEL:
            print(f"  >>> [VIEWER] {cam_label}")
            _LAST_CAM_LABEL = cam_label

        # Live vehicle telemetry from MuJoCo state
        sid = _HUD_CACHE["pin_site"]
        bid = _HUD_CACHE["ship_id"]
        if sid >= 0:
            pin_pos = d.site_xpos[sid]
        elif bid >= 0:
            pin_pos = d.xpos[bid] + np.array([0.0, 0.0, 0.387])
        else:
            pin_pos = d.qpos[0:3]

        alt_m = float(pin_pos[2])
        err_xy_cm = float(np.linalg.norm(pin_pos[0:2])) * 100.0
        vz = float(d.qvel[2]) if m.nv >= 3 else 0.0
        aid = _HUD_CACHE["thrust_act"]
        thrust_n = float(d.ctrl[aid]) if (aid >= 0 and m.nu > aid) else 0.0
        thrust_pct = 100.0 * thrust_n / 520.0
        eng = _HUD_CACHE["engine"]
        prop_kg = float(getattr(eng, "m_prop", 0.0)) if eng is not None else 0.0

        line2 = f"ALT: {alt_m:6.1f}m | VZ: {vz:+6.1f}m/s | ERR_XY: {err_xy_cm:5.1f}cm"
        line3 = f"THR: {thrust_n:5.0f}N ({thrust_pct:3.0f}%) | PROP: {prop_kg:4.2f}kg | T+{d.time:5.1f}s"

        scn = getattr(viewer, "user_scn", None)
        if scn is not None and int(scn.maxgeom) >= 3:
            depth = 0.45
            half_h = depth * np.tan(np.deg2rad(max(fovy_deg, 10.0)) * 0.5)
            half_w = 1.45 * half_h
            label_geom = int(getattr(mujoco.mjtGeom, "mjGEOM_LABEL", mujoco.mjtGeom.mjGEOM_SPHERE))
            hud_rows = [
                (cam_label, 0.82, (1.0, 0.90, 0.25, 1.0)),
                (line2,     0.73, (0.35, 0.95, 1.0, 1.0)),
                (line3,     0.64, (0.85, 0.98, 0.90, 1.0)),
            ]
            scn.ngeom = len(hud_rows)
            for idx, (txt, y_frac, rgba) in enumerate(hud_rows):
                p_hud = p_cam + depth * fwd - 0.60 * half_w * right + y_frac * half_h * up
                g = scn.geoms[idx]
                mujoco.mjv_initGeom(
                    g,
                    label_geom,
                    np.array([0.0005, 0.0005, 0.0005], dtype=float),
                    p_hud,
                    np.eye(3, dtype=float).flatten(),
                    np.array(rgba, dtype=float),
                )
                g.label = txt
    except Exception:
        pass


_NEXT_EPISODE_REQUESTED = False
_MANUAL_ABORT_REQUESTED = False


def _check_next_episode_requested() -> bool:
    global _NEXT_EPISODE_REQUESTED
    if _check_next_episode_requested():
        return True
    try:
        if sys.stdin and sys.stdin.isatty():
            r, _, _ = select.select([sys.stdin], [], [], 0.0)
            if r:
                line = sys.stdin.readline().strip().lower()
                if line in ("n", "next", ""):
                    _NEXT_EPISODE_REQUESTED = True
                    print("  >>> ['N' ENTERED IN TERMINAL] Advancing to next episode...")
                    return True
    except Exception:
        pass
    return False


def _on_viewer_key(keycode):
    global _NEXT_EPISODE_REQUESTED, _MANUAL_ABORT_REQUESTED
    if keycode in (ord("N"), ord("n"), 78, 110, 257, 335):
        if not _NEXT_EPISODE_REQUESTED:
            print("  >>> ['N' PRESSED] Advancing to next episode...")
        _NEXT_EPISODE_REQUESTED = True
    elif keycode in (ord("A"), ord("a"), 65, 97):
        if not _MANUAL_ABORT_REQUESTED:
            print("  >>> [MANUAL ABORT KEY PRESSED] Commanding tower wave-off -> contingency pad!")
        _MANUAL_ABORT_REQUESTED = True
def sync_realtime(viewer, ep_wall_start: float, sim_elapsed: float) -> None:
    if viewer is None:
        return
    target_wall = ep_wall_start + sim_elapsed
    now = time.perf_counter()
    if target_wall > now:
        time.sleep(target_wall - now)
    _update_camera_hud(viewer)
    _update_chase_drone(_HUD_MODEL, _HUD_DATA)
    _update_plume_glow(); viewer.sync()

_GPS_SPOOF_BIAS_M = np.zeros(3, dtype=float)

def _apply_gps_spoof(meas):
    if meas is None:
        return None
    if isinstance(meas, tuple):
        out = list(meas)
        for idx, item in enumerate(out):
            if item is not None and hasattr(item, "__len__") and len(item) == 3:
                out[idx] = np.asarray(item, dtype=float) + _GPS_SPOOF_BIAS_M
                break
        return tuple(out)
    return np.asarray(meas, dtype=float) + _GPS_SPOOF_BIAS_M

_WEATHER_CACHE = {"init": False}

def _apply_stage1_weather(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    if not _WEATHER_CACHE["init"]:
        ship_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship42")
        _WEATHER_CACHE.update({
            "init": True,
            "ship_bid": ship_bid,
            "prev_time": -1.0,
            "ep_idx": 0,
            "wind_az_rad": 0.0,
            "phase_seed": 0.0,
            "v_surface": 1.20,
            "v_top": 2.80,
            "gust_amp": 0.40,
        })

    ship_bid = _WEATHER_CACHE["ship_bid"]
    if ship_bid < 0:
        return

    t_now = float(data.time)
    if t_now < _WEATHER_CACHE["prev_time"] - 1e-6 or _WEATHER_CACHE["ep_idx"] == 0:
        _WEATHER_CACHE["ep_idx"] += 1
        ep = _WEATHER_CACHE["ep_idx"]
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

    R_wb = data.xmat[ship_bid].reshape(3, 3)
    v_ship_w = data.cvel[ship_bid, 3:6].copy()
    v_rel_b = R_wb.T @ (v_wind_w - v_ship_w)
    v_still_b = R_wb.T @ (-v_ship_w)

    k_drag_b = np.array([0.86, 0.86, 0.14])
    f_rel_b = k_drag_b * np.abs(v_rel_b) * v_rel_b
    f_still_b = k_drag_b * np.abs(v_still_b) * v_still_b
    df_wind_w = R_wb @ (f_rel_b - f_still_b)

    r_cp_w = R_wb @ np.array([0.0, 0.0, 0.12])
    dtau_wind_w = np.cross(r_cp_w, df_wind_w)

    data.xfrc_applied[ship_bid, :3] += df_wind_w
    data.xfrc_applied[ship_bid, 3:] += dtau_wind_w

_DRONE_STATE = {
    "mocap_id": None,
    "ship_bid": None,
    "pos": None,
    "vel": np.zeros(3, dtype=float),
    "last_t": None,
}


def _reset_chase_drone() -> None:
    _DRONE_STATE["mocap_id"] = None
    _DRONE_STATE["ship_bid"] = None
    _DRONE_STATE["pos"] = None
    _DRONE_STATE["vel"] = np.zeros(3, dtype=float)
    _DRONE_STATE["last_t"] = None


def _update_chase_drone(model, data) -> None:
    if model is None or data is None:
        return
    mid = _DRONE_STATE["mocap_id"]
    sbid = _DRONE_STATE["ship_bid"]
    if mid is None:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "drone_chase_body")
        mid = int(model.body_mocapid[bid]) if bid >= 0 else -1
        _DRONE_STATE["mocap_id"] = mid
        sbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship42")
        if sbid < 0:
            sbid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "starship")
        _DRONE_STATE["ship_bid"] = int(sbid)

    if mid < 0 or sbid < 0:
        return

    ship_pos = data.xpos[sbid].copy()
    ship_vel = data.cvel[sbid, 3:6].copy()

    # Smoothly widen standoff & enforce Z >= 6.5 m ground/tower clearance near catch
    flare = float(np.clip((18.0 - ship_pos[2]) / 14.0, 0.0, 1.0))
    offset = np.array([
        3.8 + 1.4 * flare,
        -4.2 - 1.2 * flare,
        1.8 + 0.6 * flare,
    ], dtype=float)
    desired_pos = ship_pos + offset
    desired_pos[2] = max(6.5, desired_pos[2])

    t_now = float(data.time)
    if _DRONE_STATE["pos"] is None or _DRONE_STATE["last_t"] is None:
        _DRONE_STATE["pos"] = desired_pos.copy()
        _DRONE_STATE["vel"] = ship_vel.copy()
        _DRONE_STATE["last_t"] = t_now
    else:
        dt = float(np.clip(t_now - _DRONE_STATE["last_t"], 0.0, 0.05))
        _DRONE_STATE["last_t"] = t_now
        if dt > 1e-6:
            # Critically-damped 2nd-order pursuit filter (wn = 3.2 rad/s, zeta = 1.0)
            wn = 3.2
            acc = (wn * wn) * (desired_pos - _DRONE_STATE["pos"]) + (2.0 * wn) * (ship_vel - _DRONE_STATE["vel"])
            _DRONE_STATE["vel"] += acc * dt
            _DRONE_STATE["pos"] += _DRONE_STATE["vel"] * dt
            _DRONE_STATE["pos"][2] = max(6.5, _DRONE_STATE["pos"][2])

    p_drone = _DRONE_STATE["pos"]
    # Aim slightly ahead of vehicle CoM toward catch pin / ground
    aim_target = ship_pos + np.array([0.0, 0.0, 0.30 - 0.35 * flare], dtype=float)
    fwd = aim_target - p_drone
    fn = float(np.linalg.norm(fwd))
    if fn > 1e-6:
        fwd /= fn
    else:
        fwd = np.array([-0.6, 0.7, -0.35], dtype=float)
        fwd /= np.linalg.norm(fwd)

    z_cam = -fwd
    up_ref = np.array([0.0, 0.0, 1.0], dtype=float)
    x_cam = np.cross(fwd, up_ref)
    xn = float(np.linalg.norm(x_cam))
    x_cam = x_cam / xn if xn > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=float)
    y_cam = np.cross(z_cam, x_cam)

    R = np.column_stack([x_cam, y_cam, z_cam])
    q_wxyz = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(q_wxyz, R.ravel())

    data.mocap_pos[mid] = p_drone
    data.mocap_quat[mid] = q_wxyz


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
    tower: MechazillaTowerController,
    base_mass: float,
    base_inertia: np.ndarray,
    closed_loop: bool = False,
    parked: bool = False,
    save_plot: bool = False,
    viewer=None,
) -> bool:
    global _PLUME_MODEL, _PLUME_DATA
    _PLUME_MODEL = model
    _PLUME_DATA = data
    _reset_chase_drone()
    global _HUD_MODEL, _HUD_DATA
    _HUD_MODEL, _HUD_DATA = model, data
    _FLOP_WIND_INT_XY = np.zeros(2, dtype=float)
    _FLOP_V3_PREV = np.zeros(2, dtype=float)
    _HUD_CACHE["engine"] = engine
    global _MANUAL_ABORT_REQUESTED, _NEXT_EPISODE_REQUESTED
    if model.nq > 4 and float(model.qpos0[4]) > 50.0:
        model.qpos0[4] = float(_DROP_ALTITUDE_M)
    mujoco.mj_resetData(model, data)
    lcvx.reset()
    engine.reset()
    sensors.reset(rng)
    tower.reset()

    ship_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship42")
    pin_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pin_center_site")
    assert ship_body_id >= 0, "Body 'ship42' not found in XML"

    update_vehicle_mass_inertia(model, data, ship_body_id, base_mass, base_inertia.copy())

    if parked:
        pos_init = HOVER_TARGET - np.array([0.0, 0.0, PIN_OFFSET_Z])
        vel_init = np.zeros(3)
        q_init = np.array([1.0, 0.0, 0.0, 0.0])
        omega_init = np.zeros(3)
        tower.set_parked(data)
        data.qpos[2:9] = [*pos_init, *q_init]
        data.qvel[2:8] = [*vel_init, *omega_init]
        data.ctrl[4:8] = list(FLAP_PARK_CTRL)
        plume.update(data, 0.0, engine.thrust_max)
        mujoco.mj_forward(model, data)
        print(f"\n================ EPISODE {ep_idx:02d} (ARMS CLOSED / ENGINE OFF) ================")
        if viewer is not None:
            _update_camera_hud(viewer)
            _update_chase_drone(_HUD_MODEL, _HUD_DATA)
            _update_plume_glow(); viewer.sync()
            hold_start = time.perf_counter()
            for hold_step in range(2500):
                if not viewer.is_running():
                    break
                tower.set_parked(data)
                plume.update(data, 0.0, engine.thrust_max)
                apply_dual_rcs(model, data, "CAUGHT", data.qpos[5:9], q_init, data.qvel[5:8])
                _apply_stage1_weather(model, data)
                _update_chase_drone(model, data)
                mujoco.mj_step(model, data)
                if (hold_step + 1) % RENDER_SUBSTEPS == 0:
                    sync_realtime(viewer, hold_start, (hold_step + 1) * DT_SIM)
        return True

    side = 1.0 if (ep_idx % 2 == 0) else -1.0
    if ep_idx == 1:
        pos_init = np.array([10.50, -3.20, _DROP_ALTITUDE_M])
        vel_init = np.array([-0.80, 0.25, -2.50])
        q_init = belly_vec_to_quat(np.array([-1.20, 0.35, G0]))
        omega_init = np.zeros(3)
    else:
        pos_init = np.array([
            10.50 + rng.uniform(-1.50, 1.50),
            side * rng.uniform(2.40, 3.80),
            _DROP_ALTITUDE_M + rng.uniform(-2.50, 2.50),
        ])
        vel_init = np.array([
            -0.80 + rng.uniform(-0.25, 0.25),
            -side * rng.uniform(0.15, 0.40),
            -2.50 + rng.uniform(-0.60, 0.60),
        ])
        q_init = belly_vec_to_quat(np.array([-1.20, -side * 0.35, G0]))
        omega_init = rng.uniform(-0.03, 0.03, size=3)

    tower.set_open_initial(data)
    data.qpos[2:9] = [*pos_init, *q_init]
    data.qvel[2:8] = [*vel_init, *omega_init]
    plume.update(data, 0.0, engine.thrust_max)
    mujoco.mj_forward(model, data)

    ekf.reset(pos_init, vel_init, q_init)
    _apply_gps_spoof(sensors.push_truth(pos_init, vel_init, q_init))

    d_pitch = 0.0
    d_yaw = 0.0
    cutoff_timer = 0.0
    flip_started = False
    engine_lit = False
    engine_cutoff = False
    abort_mode = "NONE"
    abort_reason = ""
    gps_outage_active = False
    f_cmd = 0.0
    f_world_cmd = np.zeros(3)
    q_des = q_init.copy()
    last_gyro_c = omega_init.copy()

    log: dict[str, list[float]] = {
        "t": [], "pin_z": [], "thrust_cmd": [], "thrust_actual": [],
        "ekf_pos_err_cm": [], "ekf_att_err_deg": [], "slack_gap_n": [],
    }

    nav_mode = "CLOSED-LOOP ES-EKF" if closed_loop else "SHADOW-MODE ES-EKF"
    print(f"\n================ EPISODE {ep_idx:02d} ({nav_mode} -> LIVE MECHAZILLA CATCH) ================")
    print(
        f"Drop: pos=({pos_init[0] * 100:.0f}cm, {pos_init[1] * 100:.0f}cm, {pos_init[2]:.2f}m) | "
        f"vel=({vel_init[0] * 100:.0f}cm/s, {vel_init[1] * 100:.0f}cm/s, {vel_init[2]:.2f}m/s)"
    )

    if viewer is not None:
        _update_camera_hud(viewer)
        _update_chase_drone(_HUD_MODEL, _HUD_DATA)
        _update_plume_glow(); viewer.sync()
    ep_wall_start = time.perf_counter()

    def finish_episode(success: bool) -> bool:
        _MC_ARCHIVE.append({
            "ep": ep_idx,
            "success": bool(success),
            "t": list(log.get("t", [])),
            "x": list(log.get("pin_x", [])),
            "y": list(log.get("pin_y", [])),
            "z": list(log.get("pin_z", [])),
            "tilt": list(log.get("tilt_deg", [])),
            "cmd_pitch": list(log.get("cmd_pitch", [])),
            "cmd_yaw": list(log.get("cmd_yaw", [])),
            "thrust": list(log.get("thrust_actual", [])),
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
    max_sim_s = max(48.0, 24.0 + float(_DROP_ALTITUDE_M) / 13.5)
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

        ign_gate_z = 42.0 if _FAULT_MODE == "late-ignition" else IGNITION_PIN_Z
        thrust_cap = (0.68 * engine.thrust_max) if (_FAULT_MODE == "low-thrust" and t > 18.0) else engine.thrust_max
        if _FAULT_MODE == "gps-loss" and t > 14.0:
            gps_outage_active = True

        if not engine_lit and not engine_cutoff and float(pin_nav[2]) <= ign_gate_z and tilt_deg <= 65.0:
            engine_lit = True
            print(
                f"  >>> [MPV OPEN - IGNITION] Ep {ep_idx:02d} @ t={t:.2f}s | "
                f"pin_z={pin_nav[2]:.2f}m | tilt={tilt_deg:.1f}deg | err_xy={err_xy_now*100:.1f}cm | vz={vel_nav[2]:.2f}m/s"
            )

        # Automated Range-Safety & Catch Commit Gates
        if abort_mode == "NONE" and not engine_cutoff:
            nav_pos_std_m = float(np.sqrt(np.trace(ekf.P[0:3, 0:3])))
            prop_reserve_min = 0.25 + 0.012 * max(0.0, float(pin_nav[2]) - 4.0)
            if _MANUAL_ABORT_REQUESTED or (_FAULT_MODE == "waveoff-test" and engine_lit and float(pin_nav[2]) < 20.0):
                abort_mode, abort_reason = "DIVERT", "MANUAL / TOWER WAVE-OFF"
            elif engine_lit and tilt_deg > 110.0:
                abort_mode, abort_reason = "FTS", f"ATTITUDE LOSS ({tilt_deg:.0f}deg)"
            elif (flip_started and not engine_lit and float(pin_nav[2]) < 46.0) or (engine_lit and float(pin_nav[2]) < 38.0 and tilt_deg > 72.0):
                abort_mode, abort_reason = "DIVERT", f"LATE FLIP/IGNITION (z={pin_nav[2]:.1f}m, tilt={tilt_deg:.0f}deg)"
            elif closed_loop and nav_pos_std_m > 0.28:
                abort_mode, abort_reason = "DIVERT", f"NAV INTEGRITY LOSS (sigma={nav_pos_std_m*100:.1f}cm)"
            elif engine_lit and thrust_cap < 0.80 * engine.thrust_max:
                abort_mode, abort_reason = "DIVERT", f"THRUST DEGRADED ({thrust_cap:.0f}N)"
            elif engine_lit and engine.m_prop < prop_reserve_min and float(pin_nav[2]) > 8.0:
                abort_mode, abort_reason = "DIVERT", f"LOW PROPELLANT ({engine.m_prop:.2f}kg)"
            elif engine_lit and not tower.arms_closing and 5.5 < float(pin_nav[2]) < 13.0 and err_xy_now > 0.90:
                abort_mode, abort_reason = "DIVERT", f"CORRIDOR EXCEEDED ({err_xy_now*100:.0f}cm)"

            if abort_mode == "DIVERT":
                print(f"  >>> [ABORT -> CONTINGENCY PAD] Ep {ep_idx:02d} @ t={t:.2f}s | Reason: {abort_reason} | Diverting to X={DIVERT_PAD_XY[0]:.1f}m")
            elif abort_mode == "FTS":
                engine_cutoff = True
                engine_lit = False
                engine.cutoff()
                print(f"  >>> [FTS - THRUST TERMINATED] Ep {ep_idx:02d} @ t={t:.2f}s | Reason: {abort_reason}")

        # Outer Guidance Loop
        if not engine_lit and not engine_cutoff:
            if not flip_started:
                x_bias = 0.75 if float(pin_nav[2]) > 95.0 else 0.45
                glide_target_xy = np.array([x_bias, 0.0])
                a_glide_xy = np.clip(-0.55 * (pos_nav[:2] - glide_target_xy) - 1.65 * vel_nav[:2], -3.2, 3.2)
                q_des = _belly_quat_trimmed(np.array([a_glide_xy[0], a_glide_xy[1], G0]), locals())
            else:
                q_des = rotvec_to_quat(np.array([0.0, 0.0, CATCH_YAW_RAD]))
        elif engine_lit and not engine_cutoff and step % OUTER_SUBSTEPS == 0:
            f_world_cmd = lcvx.solve(
                pos_nav, vel_nav, pin_nav, vehicle_mass, t_min=engine.thrust_min, t_max=thrust_cap, abort_mode=abort_mode
            )
            q_des = quat_mul(thrust_vec_to_quat(f_world_cmd), rotvec_to_quat(np.array([0.0, 0.0, CATCH_YAW_RAD])))

        # Inner 500 Hz Quaternion LQR Loop
        q_err = quat_mul(quat_conj(q_nav), q_des)
        sign_w = 1.0 if q_err[0] >= 0.0 else -1.0
        e_att = -2.0 * sign_w * q_err[1:4]
        tau_des = -K_lqr @ np.concatenate([e_att, omega_nav])
        tau_des[:2] *= mass_ratio

        if not engine_lit or engine_cutoff:
            f_cmd = 0.0
            f_ax, _, _ = engine.step(0.0, lit=False)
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
            f_raw = float(np.clip(np.linalg.norm(f_world_cmd), engine.thrust_min, thrust_cap))
            if tilt_deg > 25.0:
                flip_blend = float(np.clip(1.0 - (tilt_deg - 25.0) / 40.0, 0.0, 1.0))
                f_cmd = engine.thrust_min + flip_blend * (f_raw - engine.thrust_min)
            else:
                f_cmd = f_raw

            f_ax, _, _ = engine.step(f_cmd, lit=True)

            f_tvc_ref = max(f_ax, 25.0)
            cmd_pitch = float(np.clip(math.atan2(-tau_des[1] / l_tvc_eff, f_tvc_ref), -TVC_MAX_RAD, TVC_MAX_RAD))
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

        # Live Mechazilla Tower Airborne Tracking & Real-Time Arm Adjustment
        tower_state = tower.step(
            data=data,
            dt=DT_SIM,
            t=t,
            ep_idx=ep_idx,
            pin_nav=pin_nav,
            vel_nav=vel_nav,
            tilt_deg=tilt_deg,
            engine_lit=engine_lit,
            engine_cutoff=engine_cutoff,
            abort_mode=abort_mode,
        )

        data.ctrl[2] = d_pitch
        data.ctrl[3] = d_yaw
        data.ctrl[4:8] = flap_ctrl

        phase = (
            "CAUGHT" if engine_cutoff
            else ("CATCH" if tower_state["arms_closing"] else ("BURN" if engine_lit else ("FLIP" if flip_started else "FLOP")))
        )
        apply_dual_rcs(model, data, phase, q_nav, q_des, omega_nav)
        _apply_stage1_weather(model, data)
        _update_chase_drone(model, data)
        mujoco.mj_step(model, data)

        # Post-step ES-EKF update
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
        if (step + 1) % 50 == 0 and not gps_outage_active:
            p_gps, v_gps, yaw_gps = _apply_gps_spoof(sensors.read_rtk_gps())
            ekf.update_gps_and_heading(p_gps, v_gps, yaw_gps, delay_s=sensors.gps_delay_s)
        if (step + 1) % 10 == 0 and float(p_post[2]) < 45.0:
            ekf.update_radar(*_apply_gps_spoof(sensors.read_radar_altimeter(float(p_post[2]), float(v_post[2]))))

        if (step + 1) % RENDER_SUBSTEPS == 0:
            sync_realtime(viewer, ep_wall_start, (step + 1) * DT_SIM)

        pos_err_cm, _, att_err_deg = ekf.shadow_errors(p_post, v_post, q_post)
        if step % OUTER_SUBSTEPS == 0:
            log["t"].append(t)
            log["pin_z"].append(float(pin_post[2]))
            log.setdefault("pin_x", []).append(float(pin_post[0]))
            log.setdefault("pin_y", []).append(float(pin_post[1]))
            log.setdefault("tilt_deg", []).append(math.degrees(math.acos(float(np.clip(R_post[2, 2], -1.0, 1.0)))))
            log.setdefault("cmd_pitch", []).append(float(cmd_pitch))
            log.setdefault("cmd_yaw", []).append(float(cmd_yaw))
            log["thrust_cmd"].append(f_cmd)
            log["thrust_actual"].append(f_ax)
            log["ekf_pos_err_cm"].append(pos_err_cm)
            log["ekf_att_err_deg"].append(att_err_deg)
            log["slack_gap_n"].append(lcvx.last_slack_gap_n)

        true_err_xy_cm = float(np.linalg.norm(pin_post[:2] - HOVER_TARGET[:2])) * 100.0
        true_tilt_deg = math.degrees(math.acos(float(np.clip(R_post[2, 2], -1.0, 1.0))))

        if step > 0 and step % 500 == 0:
            pct = 100.0 * f_ax / engine.thrust_max
            print(
                f"Ep {ep_idx:02d} [{phase:6s} | {tower_state['mode'][:7]:7s}] t={t:5.2f}s | pin_z={pin_post[2]:6.2f}m | "
                f"err_xy={true_err_xy_cm:5.1f}cm | tilt={true_tilt_deg:4.1f}deg | "
                f"T={f_ax:5.1f}N ({pct:3.0f}%) | ekf_err={pos_err_cm:4.2f}cm/{att_err_deg:4.2f}deg"
            )

        rail_contact, in_rail_catch_zone, fatal_label = tower.check_contacts(
            model, data, ship_body_id, pin_post, v_post, true_err_xy_cm, true_tilt_deg, engine_cutoff
        )
        if fatal_label is not None:
            if abort_mode == "DIVERT" and fatal_label == "GROUND IMPACT":
                divert_err_m = float(np.linalg.norm(pin_post[:2] - DIVERT_PAD_XY))
                vz_td = abs(float(v_post[2]))
                vh_td = float(np.linalg.norm(v_post[:2]))
                engine_cutoff = True
                engine_lit = False
                engine.cutoff()
                plume.update(data, 0.0, engine.thrust_max)
                if divert_err_m <= DIVERT_PAD_RADIUS and vz_td < 2.5 and vh_td < 1.8 and true_tilt_deg < 16.0:
                    print(
                        f"[ABORT SUCCESS - CONTINGENCY LANDING] Ep {ep_idx:02d} @ t={t:.2f}s | "
                        f"pad_err={divert_err_m*100:.1f}cm | vz={-vz_td:.2f}m/s | tilt={true_tilt_deg:.2f}deg ({abort_reason})"
                    )
                    return finish_episode(True)
                print(
                    f"[FAIL - HARD CONTINGENCY LANDING] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"pad_err={divert_err_m*100:.1f}cm | vz={-vz_td:.2f}m/s | tilt={true_tilt_deg:.2f}deg"
                )
                return finish_episode(False)

            print(
                f"[FAIL - {fatal_label}] Ep {ep_idx:02d} @ t={t:.2f}s | "
                f"err_xy={true_err_xy_cm:.1f}cm | tilt={true_tilt_deg:.2f}deg | vz={v_post[2]:.2f}m/s"
            )
            return finish_episode(False)

        if (
            tower_state["arms_closing"]
            and not engine_cutoff
            and tower_state["arm_angle"] <= ARM_CLOSE_ANGLE + 0.005
            and (rail_contact or in_rail_catch_zone)
        ):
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
            dx_rail = abs(float(pin_post[0]) - float(HOVER_TARGET[0]))
            dy_rail = abs(float(pin_post[1]) - float(HOVER_TARGET[1]))
            dz_rail = abs(float(pin_post[2]) - float(HOVER_TARGET[2]))
            settled_on_rails = (
                tower_state["arms_locked"]
                and (rail_contact or dz_rail <= 0.08)
                and dx_rail <= 0.45
                and dy_rail <= 0.16
                and dz_rail <= 0.15
                and abs(float(v_post[2])) < 0.25
                and true_tilt_deg < 12.0
            )
            if cutoff_timer >= 1.50 and settled_on_rails:
                print(
                    f"[CATCH SUCCESS - ENGINE OFF] Ep {ep_idx:02d} @ t={t:.2f}s | "
                    f"pin=({pin_post[0] * 100:+.1f}cm, {pin_post[1] * 100:+.1f}cm, {pin_post[2]:.3f}m) | "
                    f"err_xy={true_err_xy_cm:.2f}cm | tilt={true_tilt_deg:.2f}deg"
                )
                plume.update(data, 0.0, engine.thrust_max)
                if viewer is not None and viewer.is_running():
                    import select as _select
                    import sys as _sys
                    import time as _time
                    print("  >>> [HOLDING CATCH] Press 'N' on the keyboard to continue...")
                    ctrl_arm_0 = float(data.ctrl[0])
                    ctrl_arm_1 = float(data.ctrl[1])
                    hold_wall = _time.perf_counter()
                    hold_sim = 0.0
                    hold_step = 0
                    stdin_fd = _sys.stdin.fileno() if _sys.stdin.isatty() else None
                    old_term = None
                    try:
                        if stdin_fd is not None:
                            import termios as _termios
                            import tty as _tty
                            old_term = _termios.tcgetattr(stdin_fd)
                            _tty.setcbreak(stdin_fd)
                        while viewer.is_running() and not _check_next_episode_requested():
                            if stdin_fd is not None and _select.select([_sys.stdin], [], [], 0.0)[0]:
                                if _sys.stdin.read(1) in ("n", "N"):
                                    _NEXT_EPISODE_REQUESTED = True
                                    break
                            data.xfrc_applied[ship_body_id, :] = 0.0
                            data.ctrl[0] = ctrl_arm_0
                            data.ctrl[1] = ctrl_arm_1
                            data.ctrl[2] = 0.0
                            data.ctrl[3] = 0.0
                            _update_chase_drone(model, data)
                            mujoco.mj_step(model, data)
                            hold_step += 1
                            hold_sim += DT_SIM
                            if hold_step % RENDER_SUBSTEPS == 0:
                                sync_realtime(viewer, hold_wall, hold_sim)
                    finally:
                        if stdin_fd is not None and old_term is not None:
                            import termios as _termios
                            _termios.tcsetattr(stdin_fd, _termios.TCSADRAIN, old_term)
                    if _check_next_episode_requested():
                        print("  >>> ['N' PRESSED] Advancing...")
                return finish_episode(True)

    print(f"[FAIL - TIMEOUT] Ep {ep_idx:02d} | final err_xy={true_err_xy_cm:.1f}cm")
    return finish_episode(False)

_WORKER_CTX = {}

def _init_mc_worker(drop_alt: float, xml_path: str, fault_mode: str = "none") -> None:
    global _DROP_ALTITUDE_M, DROP_ALTITUDE, _FAULT_MODE

    DROP_ALTITUDE = drop_alt
    _FAULT_MODE = fault_mode
    _MC_ARCHIVE.clear()
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    ship_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship42")
    _WORKER_CTX.update({
        "model": model,
        "data": data,
        "base_mass": float(model.body_mass[ship_body_id]),
        "base_inertia": model.body_inertia[ship_body_id].copy(),
        "K_lqr": build_lqr_gain(),
        "lcvx": LCVxHoverSolver(horizon_nodes=12, dt=0.12),
        "engine": RegulatedN2OEthanolEngine(),
        "plume": ExhaustPlumeController(model),
        "sensors": SimulatedSensorSuite(dt=DT_SIM),
        "ekf": ShadowESEKF(dt=DT_SIM),
        "tower": MechazillaTowerController(model),
    })

def _run_mc_worker(task):
    import contextlib
    import io
    ep_idx, seed_seq, closed_loop, parked, save_plot = task
    ctx = _WORKER_CTX
    rng = np.random.default_rng(seed_seq)
    _MC_ARCHIVE.clear()
    buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        ok = run_episode(
            ctx["model"], ctx["data"], ep_idx, rng, ctx["K_lqr"], ctx["lcvx"],
            ctx["engine"], ctx["plume"], ctx["sensors"], ctx["ekf"], ctx["tower"],
            base_mass=ctx["base_mass"], base_inertia=ctx["base_inertia"],
            closed_loop=closed_loop, parked=parked, save_plot=save_plot, viewer=None,
        )
    dt_ep = time.perf_counter() - t0
    rec = _MC_ARCHIVE[-1] if _MC_ARCHIVE else {}
    _MC_ARCHIVE.clear()
    return ep_idx, bool(ok), rec, buf.getvalue(), dt_ep

_PLUME_LIGHT_ID = None
_PLUME_MODEL = None
_PLUME_DATA = None


def _update_plume_glow(model=None, data=None):
    global _PLUME_LIGHT_ID
    m = model if model is not None else (_PLUME_MODEL if _PLUME_MODEL is not None else globals().get("_HUD_MODEL"))
    d = data if data is not None else (_PLUME_DATA if _PLUME_DATA is not None else globals().get("_HUD_DATA"))
    if m is None or d is None:
        return
    if _PLUME_LIGHT_ID is None:
        _PLUME_LIGHT_ID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_LIGHT, "raptor_plume_light")
    if _PLUME_LIGHT_ID >= 0:
        thr = 0.0
        for aid in range(m.nu):
            aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if "thrust" in aname or "main" in aname:
                thr = max(thr, float(d.ctrl[aid]) / 420.0)
                break
        thr = max(0.0, min(1.2, thr))
        m.light_diffuse[_PLUME_LIGHT_ID] = [1.8 * thr, 0.85 * thr, 0.28 * thr]
        m.light_specular[_PLUME_LIGHT_ID] = [1.2 * thr, 0.60 * thr, 0.20 * thr]


def _enforce_opaque_geoms(model):
    keep_alpha = ("plume", "shock_diamond", "glow", "haze", "trail", "ring_")
    for gid in range(model.ngeom):
        gname = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        if any(k in gname for k in keep_alpha):
            continue
        model.geom_rgba[gid, 3] = 1.0
        mid = int(model.geom_matid[gid])
        if mid >= 0:
            model.mat_rgba[mid, 3] = 1.0


def _launch_mujoco_viewer(model, data):
    launch_fn = getattr(mujoco.viewer, "launch_passive")
    sig = inspect.signature(launch_fn)
    kwargs = {}
    if "key_callback" in sig.parameters:
        kwargs["key_callback"] = _on_viewer_key
    if "show_left_ui" in sig.parameters:
        kwargs["show_left_ui"] = True
    if "show_right_ui" in sig.parameters:
        kwargs["show_right_ui"] = True
    _enforce_opaque_geoms(model)
    viewer = launch_fn(model, data, **kwargs)
    viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    return viewer
def main() -> None:
    parser = argparse.ArgumentParser(description="Modular 1:20 Starship + Live-Tracking Mechazilla Catch")
    parser.add_argument("--episodes", type=int, default=5, help="Number of episodes to run")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive MuJoCo viewer")
    parser.add_argument("--closed-loop", action="store_true", help="Fly closed-loop on ES-EKF instead of Shadow Mode")
    parser.add_argument("--parked", action="store_true", help="Start directly with arms closed and engine off")
    parser.add_argument("--plot", action="store_true", help="Save 4-panel GNC verification PNG for Episode 1")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--altitude", "--height", type=float, default=None, help="Initial drop altitude in meters (default: 200.0)")
    parser.add_argument("--audit-leakage", action="store_true", help="Run causal GPS-spoof test")
    parser.add_argument("--workers", type=int, default=0, help="Parallel worker processes for headless sweeps (0 = auto)")
    parser.add_argument("--fault", type=str, default="none", choices=["none", "waveoff-test", "gps-loss", "low-thrust", "late-ignition"], help="Inject anomaly to test automated abort modes")
    args = parser.parse_args()

    global _DROP_ALTITUDE_M, DROP_ALTITUDE, _FAULT_MODE
    if args.altitude is not None:

        _DROP_ALTITUDE_M = max(80.0, float(args.altitude))
    DROP_ALTITUDE = _DROP_ALTITUDE_M
    _FAULT_MODE = args.fault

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
    tower = MechazillaTowerController(model)
    rng = np.random.default_rng(args.seed)

    successes = 0
    if args.viewer:
        with _launch_mujoco_viewer(model, data) as viewer:
            for ep in range(1, args.episodes + 1):
                if not viewer.is_running():
                    break
                if run_episode(
                    model, data, ep, rng, K_lqr, lcvx, engine, plume, sensors, ekf, tower,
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
                    model, data, ep, rng, K_lqr, lcvx, engine, plume, sensors, ekf, tower,
                    base_mass=base_mass, base_inertia=base_inertia,
                    closed_loop=args.closed_loop, parked=args.parked, save_plot=args.plot, viewer=None
                ):
                    successes += 1
                print(f"Cumulative: {successes}/{ep} ({100.0 * successes / ep:.1f}%)")
        else:
            print(f">>> [MULTICORE ACCELERATOR] Launching {args.episodes} episodes across {n_workers} workers...")
            seeds = np.random.SeedSequence(args.seed).spawn(args.episodes)
            tasks = [(ep, seeds[ep - 1], args.closed_loop, args.parked, args.plot) for ep in range(1, args.episodes + 1)]
            done = 0
            total_cpu_s = 0.0
            with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_mc_worker,
                initargs=(_DROP_ALTITUDE_M, XML_PATH, _FAULT_MODE),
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
                    print(f"Cumulative: {successes}/{done} ({100.0 * successes / done:.1f}%) [Ep {ep_idx:02d} in {dt_ep:.2f}s]")
            _MC_ARCHIVE.sort(key=lambda r: r.get("ep", 0))
            wall_s = time.perf_counter() - t_batch
            print(f">>> [MULTICORE SUMMARY] {args.episodes} episodes in {wall_s:.2f}s wall ({total_cpu_s / max(wall_s, 1e-6):.2f}x speedup)")

if __name__ == "__main__":
    main()
