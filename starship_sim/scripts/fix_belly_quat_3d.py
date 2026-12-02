import ast
import re
from pathlib import Path
import numpy as np

# 1. Restore 3D belly_vec_to_quat in ship_gnc.py while keeping 96.0 m / 84.0 m altitude gates
gnc_path = Path("ship_gnc.py")
gnc_code = gnc_path.read_text()

gnc_code = re.sub(r"^_BELLY_INT_XY\s*=.*\n+", "", gnc_code, flags=re.M)
gnc_code = re.sub(
    r"(?m)^[ \t]*global _BELLY_INT_XY\n"
    r"^[ \t]*_perr\s*=.*\n"
    r"^[ \t]*_pnorm\s*=.*\n"
    r"^[ \t]*if _pnorm > 9\.5:\n"
    r"^[ \t]*_BELLY_INT_XY\s*=.*\n"
    r"^[ \t]*elif _pnorm < 8\.5:\n"
    r"^[ \t]*_BELLY_INT_XY\s*=.*\n"
    r"^[ \t]*[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*np\.array\(\[_perr\[0\].*\n",
    "",
    gnc_code,
)

ast.parse(gnc_code)
gnc_path.write_text(gnc_code)

import ship_gnc
q_test = ship_gnc.belly_vec_to_quat(np.array([-1.20, 0.35, 9.80665]))
assert q_test.shape == (4,) and np.isclose(np.linalg.norm(q_test), 1.0)
print(f"[OK] ship_gnc.py verified: FLIP={ship_gnc.FLIP_START_PIN_Z}m, IGN={ship_gnc.IGNITION_PIN_Z}m, q_test={np.round(q_test, 4)}")

# 2. Apply episode-resetting 3D wind-trim wrapper in gnc_catch_sim.py during FLOP flight loop
sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

sim_code = re.sub(r"^_FLOP_WIND_INT_XY\s*=.*\n+", "", sim_code, flags=re.M)
sim_code = re.sub(
    r"(?s)def _belly_quat_trimmed\(vec3, ns\):.*?(?=def _update_camera_hud\()",
    "",
    sim_code,
)
sim_code = re.sub(r"^[ \t]*_FLOP_WIND_INT_XY\s*=\s*np\.zeros\(2, dtype=float\)\s*\n", "", sim_code, flags=re.M)

# Reset _FLOP_WIND_INT_XY at the start of run_episode
sim_code, n_reset = re.subn(
    r"(^[ \t]*_HUD_MODEL, _HUD_DATA = model, data\s*\n)",
    r"\1    _FLOP_WIND_INT_XY = np.zeros(2, dtype=float)\n",
    sim_code,
    count=1,
    flags=re.M,
)
assert n_reset == 1, "Could not find _HUD_MODEL binding inside run_episode"

helper_code = '''_FLOP_WIND_INT_XY = np.zeros(2, dtype=float)


def _belly_quat_trimmed(vec3, ns):
    global _FLOP_WIND_INT_XY
    v3 = np.asarray(vec3, dtype=float).reshape(3).copy()
    perr = None
    for k in ("pos_err", "p_err", "err_pos"):
        if k in ns and ns[k] is not None:
            arr = np.asarray(ns[k], dtype=float).ravel()
            if arr.size >= 2:
                perr = arr[:2]
                break
    if perr is None:
        perr = -v3[:2] / 0.55

    pnorm = float(np.linalg.norm(perr))
    if pnorm > 9.5:
        _FLOP_WIND_INT_XY = np.zeros(2, dtype=float)
    elif pnorm < 8.5:
        _FLOP_WIND_INT_XY = np.clip(_FLOP_WIND_INT_XY + perr * 0.01, -2.8, 2.8)

    v3[0] += 0.32 * _FLOP_WIND_INT_XY[0]
    v3[1] += 0.32 * _FLOP_WIND_INT_XY[1]
    return belly_vec_to_quat(v3)


'''

assert "def _update_camera_hud(" in sim_code
sim_code = sim_code.replace("def _update_camera_hud(", helper_code + "def _update_camera_hud(", 1)

# Wrap in-flight belly_vec_to_quat(...) calls while leaving q_init = belly_vec_to_quat(...) untouched
def _replace_inflight_belly(m):
    prefix = m.group(1)
    call_expr = m.group(2)
    if "q_init" in prefix:
        return m.group(0)
    # Extract balanced parentheses argument of belly_vec_to_quat(...)
    return f"{prefix}_belly_quat_trimmed({call_expr}, locals())"

# Match balanced single-level or nested parentheses inside belly_vec_to_quat(...)
pattern = re.compile(r"^([ \t]*[^\n]*?)\bbelly_vec_to_quat\(((?:[^()]+|\([^()]*\))*)\)", re.M)
sim_code, n_wrapped = pattern.subn(_replace_inflight_belly, sim_code)
print(f"[OK] Wrapped {n_wrapped} in-flight belly_vec_to_quat() call(s) with 3D wind-bias trim.")

ast.parse(sim_code)
sim_path.write_text(sim_code)
