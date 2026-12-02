import ast
import re
from pathlib import Path

sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

# 1. Remove previous _FLOP_WIND_INT_XY / _FLOP_V3_PREV and _belly_quat_trimmed definition
sim_code = re.sub(r"^_FLOP_(?:WIND_INT_XY|V3_PREV)\s*=.*\n+", "", sim_code, flags=re.M)
sim_code = re.sub(
    r"(?s)def _belly_quat_trimmed\(vec3, ns\):.*?(?=def _update_camera_hud\()",
    "",
    sim_code,
)
sim_code = re.sub(
    r"^[ \t]*_FLOP_(?:WIND_INT_XY|V3_PREV)\s*=\s*np\.zeros\(2, dtype=float\)\s*\n",
    "",
    sim_code,
    flags=re.M,
)

# 2. Reset both filter states cleanly at the start of run_episode
sim_code, n_reset = re.subn(
    r"(^[ \t]*_HUD_MODEL, _HUD_DATA = model, data\s*\n)",
    r"\1    _FLOP_WIND_INT_XY = np.zeros(2, dtype=float)\n    _FLOP_V3_PREV = np.zeros(2, dtype=float)\n",
    sim_code,
    count=1,
    flags=re.M,
)
assert n_reset == 1, "Could not find _HUD_MODEL binding inside run_episode"

# 3. Insert overdamped, slew-limited belly-flop glide controller helper
helper_code = '''_FLOP_WIND_INT_XY = np.zeros(2, dtype=float)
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


'''

assert "def _update_camera_hud(" in sim_code, "Could not locate _update_camera_hud"
sim_code = sim_code.replace("def _update_camera_hud(", helper_code + "def _update_camera_hud(", 1)

ast.parse(sim_code)
sim_path.write_text(sim_code)
print("[OK] Applied overdamped belly-flop glide filter and 5.5-deg tilt/slew limiter.")
