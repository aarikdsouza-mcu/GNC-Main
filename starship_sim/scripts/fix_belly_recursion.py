import ast
import re
from pathlib import Path

sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

# 1. Remove previous _FLOP_WIND_INT_XY and _belly_quat_trimmed definition
sim_code = re.sub(r"^_FLOP_WIND_INT_XY\s*=.*\n+", "", sim_code, flags=re.M)
sim_code = re.sub(
    r"(?s)def _belly_quat_trimmed\(vec3, ns\):.*?(?=def _update_camera_hud\()",
    "",
    sim_code,
)

# 2. Unwrap any existing _belly_quat_trimmed(expr, locals()) back to belly_vec_to_quat(expr)
sim_code = re.sub(
    r"\b_belly_quat_trimmed\(((?:[^()]+|\([^()]*\))*),\s*locals\(\)\)",
    r"belly_vec_to_quat(\1)",
    sim_code,
)

# 3. Insert non-recursive _belly_quat_trimmed helper before _update_camera_hud
helper_code = '''_FLOP_WIND_INT_XY = np.zeros(2, dtype=float)


def _belly_quat_trimmed(vec3, ns):
    global _FLOP_WIND_INT_XY
    v3 = np.asarray(vec3, dtype=float).reshape(3).copy()
    perr = None
    for k in ("pos_err", "p_err", "err_pos", "pos_err_xy"):
        if k in ns and ns[k] is not None:
            arr = np.asarray(ns[k], dtype=float).ravel()
            if arr.size >= 2:
                perr = arr[:2]
                break
    if perr is None:
        for k in ("p_est", "pos_est", "pos_hat"):
            if k in ns and ns[k] is not None:
                arr = np.asarray(ns[k], dtype=float).ravel()
                if arr.size >= 2:
                    perr = -arr[:2]
                    break
    if perr is None:
        perr = v3[:2] / 0.55

    pnorm = float(np.linalg.norm(perr))
    if pnorm > 9.5:
        _FLOP_WIND_INT_XY = np.zeros(2, dtype=float)
    elif pnorm < 8.5:
        _FLOP_WIND_INT_XY = np.clip(_FLOP_WIND_INT_XY + perr * 0.01, -2.8, 2.8)

    v3[0] += 0.32 * _FLOP_WIND_INT_XY[0]
    v3[1] += 0.32 * _FLOP_WIND_INT_XY[1]
    return belly_vec_to_quat(v3)


'''

assert "def _update_camera_hud(" in sim_code, "Could not locate _update_camera_hud"
sim_code = sim_code.replace("def _update_camera_hud(", helper_code + "def _update_camera_hud(", 1)

# 4. Wrap ONLY in-flight belly_vec_to_quat calls inside run_episode (never inside _belly_quat_trimmed or q_init)
run_ep_idx = sim_code.index("def run_episode(")
head, tail = sim_code[:run_ep_idx], sim_code[run_ep_idx:]


def _wrap_run_ep_belly(m):
    prefix = m.group(1)
    call_expr = m.group(2)
    if "q_init" in prefix:
        return m.group(0)
    return f"{prefix}_belly_quat_trimmed({call_expr}, locals())"


pattern = re.compile(r"^([ \t]*[^\n]*?)\bbelly_vec_to_quat\(((?:[^()]+|\([^()]*\))*)\)", re.M)
tail, n_wrapped = pattern.subn(_wrap_run_ep_belly, tail)
assert n_wrapped >= 1, "Could not locate in-flight belly_vec_to_quat call inside run_episode"

sim_code = head + tail
ast.parse(sim_code)
sim_path.write_text(sim_code)
print(f"[OK] Fixed recursion and wrapped {n_wrapped} in-flight call(s) inside run_episode.")
