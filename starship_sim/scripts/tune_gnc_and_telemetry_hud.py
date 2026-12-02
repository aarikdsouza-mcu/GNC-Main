import ast
import re
import shutil
from pathlib import Path
import mujoco
import numpy as np

# 1. Backup files
for fname in ("ship_gnc.py", "gnc_catch_sim.py"):
    src = Path(fname)
    if src.exists():
        shutil.copy2(src, f"{fname}.bak_tune")

# 2. Tune flip/ignition altitude gates & belly-flop integral wind trim in ship_gnc.py
gnc_path = Path("ship_gnc.py")
gnc_code = gnc_path.read_text()

gnc_code, n_flip = re.subn(
    r"^FLIP_START_PIN_Z\s*=\s*[0-9.]+",
    "FLIP_START_PIN_Z = 96.0",
    gnc_code,
    flags=re.M,
)
gnc_code, n_ign = re.subn(
    r"^IGNITION_PIN_Z\s*=\s*[0-9.]+",
    "IGNITION_PIN_Z = 84.0",
    gnc_code,
    flags=re.M,
)
assert n_flip >= 1 and n_ign >= 1, "Could not find FLIP_START_PIN_Z / IGNITION_PIN_Z in ship_gnc.py"

# Inspect belly_vec_to_quat signature via AST and inject anti-windup integral wind-bias trim
gnc_tree = ast.parse(gnc_code)
belly_fn = next(
    (n for n in gnc_tree.body if isinstance(n, ast.FunctionDef) and n.name == "belly_vec_to_quat"),
    None,
)
assert belly_fn is not None, "Could not find belly_vec_to_quat in ship_gnc.py"
arg_names = [a.arg for a in belly_fn.args.args]
print(f"[INFO] belly_vec_to_quat args: {arg_names}")

if "_BELLY_INT_XY" not in gnc_code and len(arg_names) >= 1:
    pos_arg = arg_names[0]
    first_stmt = belly_fn.body[0]
    if (
        isinstance(first_stmt, ast.Expr)
        and isinstance(first_stmt.value, ast.Constant)
        and isinstance(first_stmt.value.value, str)
        and len(belly_fn.body) > 1
    ):
        first_stmt = belly_fn.body[1]

    lines = gnc_code.splitlines(keepends=True)
    fn_line = belly_fn.lineno - 1
    body_line = first_stmt.lineno - 1
    indent = " " * first_stmt.col_offset

    trim_code = (
        f"{indent}global _BELLY_INT_XY\n"
        f"{indent}_perr = np.asarray({pos_arg}, dtype=float)[:2]\n"
        f"{indent}_pnorm = float(np.linalg.norm(_perr))\n"
        f"{indent}if _pnorm > 9.5:\n"
        f"{indent}    _BELLY_INT_XY = np.zeros(2, dtype=float)\n"
        f"{indent}elif _pnorm < 8.5:\n"
        f"{indent}    _BELLY_INT_XY = np.clip(_BELLY_INT_XY + _perr * 0.01, -2.8, 2.8)\n"
        f"{indent}{pos_arg} = np.array([_perr[0] + 0.32 * _BELLY_INT_XY[0], _perr[1] + 0.32 * _BELLY_INT_XY[1]], dtype=float)\n"
    )
    lines.insert(body_line, trim_code)
    lines.insert(fn_line, "_BELLY_INT_XY = np.zeros(2, dtype=float)\n\n\n")
    gnc_code = "".join(lines)

ast.parse(gnc_code)
gnc_path.write_text(gnc_code)
print("[OK] ship_gnc.py: Set FLIP_START_PIN_Z=96.0m, IGNITION_PIN_Z=84.0m, and added anti-windup belly-flop wind trim.")

# 3. Upgrade HUD in gnc_catch_sim.py with live flight telemetry (Phase, Alt, Vz, Err_XY, Thrust, Prop)
sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

# Clean previous _HUD_* globals and _update_camera_hud definition
sim_code = re.sub(
    r"(?s)(?:_HUD_MODEL\s*=.*?\n+|_HUD_DATA\s*=.*?\n+|_LAST_CAM_LABEL\s*=.*?\n+|_HUD_CACHE\s*=.*?\n+)*def _update_camera_hud\([^\n]+\)[^\n]*:.*?(?=def _on_viewer_key\()",
    "",
    sim_code,
)
sim_code = re.sub(r"^[ \t]*_update_camera_hud\([^\n]*\)\s*\n", "", sim_code, flags=re.M)
sim_code = re.sub(r"^[ \t]*global _HUD_MODEL, _HUD_DATA\s*\n", "", sim_code, flags=re.M)
sim_code = re.sub(r"^[ \t]*_HUD_MODEL, _HUD_DATA\s*=\s*model, data\s*\n", "", sim_code, flags=re.M)
sim_code = re.sub(r"^[ \t]*_HUD_CACHE\[\"engine\"\]\s*=\s*engine\s*\n", "", sim_code, flags=re.M)

# Bind model, data, and engine inside run_episode via AST
sim_tree = ast.parse(sim_code)
run_ep_fn = next(
    (n for n in sim_tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_episode"),
    None,
)
assert run_ep_fn is not None, "Could not find run_episode in gnc_catch_sim.py"
first_stmt = run_ep_fn.body[0]
if (
    isinstance(first_stmt, ast.Expr)
    and isinstance(first_stmt.value, ast.Constant)
    and isinstance(first_stmt.value.value, str)
    and len(run_ep_fn.body) > 1
):
    first_stmt = run_ep_fn.body[1]

lines = sim_code.splitlines(keepends=True)
insert_idx = first_stmt.lineno - 1
indent = " " * first_stmt.col_offset
lines.insert(
    insert_idx,
    f"{indent}global _HUD_MODEL, _HUD_DATA\n"
    f"{indent}_HUD_MODEL, _HUD_DATA = model, data\n"
    f"{indent}_HUD_CACHE[\"engine\"] = engine\n",
)
sim_code = "".join(lines)

hud_block = '''_HUD_MODEL = None
_HUD_DATA = None
_LAST_CAM_LABEL = None
_HUD_CACHE = {"init": False, "ship_id": -1, "pin_site": -1, "thrust_act": -1, "engine": None}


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
        thrust_pct = 100.0 * thrust_n / 420.0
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


'''

assert "def _on_viewer_key(" in sim_code, "Could not locate _on_viewer_key in gnc_catch_sim.py"
sim_code = sim_code.replace("def _on_viewer_key(", hud_block + "def _on_viewer_key(", 1)

sim_code, n_sync = re.subn(
    r"^([ \t]*)(viewer\.sync\(\))",
    r"\1_update_camera_hud(viewer)\n\1\2",
    sim_code,
    flags=re.M,
)
assert n_sync >= 1, "Could not locate viewer.sync() in gnc_catch_sim.py"

ast.parse(sim_code)
sim_path.write_text(sim_code)
print(f"[OK] gnc_catch_sim.py: Added 3-line live telemetry + camera HUD across {n_sync} sync site(s).")
