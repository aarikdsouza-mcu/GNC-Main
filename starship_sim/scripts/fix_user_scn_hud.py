import ast
import re
from pathlib import Path

sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

# 1. Clean any prior _update_camera_hud definitions and call lines
sim_code = re.sub(
    r"(?s)(?:_HUD_WARNED\s*=.*?\n+|_LAST_CAM_LABEL\s*=.*?\n+|_HUD_MODEL\s*=.*?\n+|_HUD_DATA\s*=.*?\n+)*def _update_camera_hud\([^\n]+\)[^\n]*:.*?(?=def _on_viewer_key\()",
    "",
    sim_code,
)
sim_code = re.sub(r"^[ \t]*viewer\.user_scn\.ngeom\s*=\s*0\s*\n", "", sim_code, flags=re.M)
sim_code = re.sub(r"^[ \t]*_update_camera_hud\([^\n]*\)\s*\n", "", sim_code, flags=re.M)
sim_code = re.sub(r"^[ \t]*global _HUD_MODEL, _HUD_DATA\s*\n", "", sim_code, flags=re.M)
sim_code = re.sub(r"^[ \t]*_HUD_MODEL, _HUD_DATA\s*=\s*model, data\s*\n", "", sim_code, flags=re.M)

# 2. Locate run_episode via AST (handles multi-line signatures) and bind _HUD_MODEL, _HUD_DATA
tree = ast.parse(sim_code)
run_ep_fn = next(
    (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_episode"),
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
    f"{indent}global _HUD_MODEL, _HUD_DATA\n{indent}_HUD_MODEL, _HUD_DATA = model, data\n",
)
sim_code = "".join(lines)

# 3. Insert _update_camera_hud(viewer) using mjGEOM_LABEL (pure text, non-zero alpha)
hud_block = '''_HUD_MODEL = None
_HUD_DATA = None
_LAST_CAM_LABEL = None


def _update_camera_hud(viewer) -> None:
    global _LAST_CAM_LABEL
    if viewer is None:
        return
    m = _HUD_MODEL
    d = _HUD_DATA
    if m is None or d is None:
        return

    try:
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

        scn = getattr(viewer, "user_scn", None)
        if scn is not None and int(scn.maxgeom) > 0:
            depth = 0.45
            half_h = depth * np.tan(np.deg2rad(max(fovy_deg, 10.0)) * 0.5)
            half_w = 1.45 * half_h
            p_hud = p_cam + depth * fwd - 0.58 * half_w * right + 0.78 * half_h * up
            label_geom = int(getattr(mujoco.mjtGeom, "mjGEOM_LABEL", mujoco.mjtGeom.mjGEOM_SPHERE))
            scn.ngeom = 1
            g = scn.geoms[0]
            mujoco.mjv_initGeom(
                g,
                label_geom,
                np.array([0.0005, 0.0005, 0.0005], dtype=float),
                p_hud,
                np.eye(3, dtype=float).flatten(),
                np.array([1.0, 0.90, 0.25, 1.0], dtype=float),
            )
            g.label = cam_label
    except Exception:
        pass


'''

assert "def _on_viewer_key(" in sim_code, "Could not locate _on_viewer_key in gnc_catch_sim.py"
sim_code = sim_code.replace("def _on_viewer_key(", hud_block + "def _on_viewer_key(", 1)

# 4. Call _update_camera_hud(viewer) before every viewer.sync()
sim_code, n_sync = re.subn(
    r"^([ \t]*)(viewer\.sync\(\))",
    r"\1_update_camera_hud(viewer)\n\1\2",
    sim_code,
    flags=re.M,
)
assert n_sync >= 1, "Could not locate viewer.sync() in gnc_catch_sim.py"

ast.parse(sim_code)
sim_path.write_text(sim_code)
print(f"[OK] Hooked _update_camera_hud(viewer) across {n_sync} viewer.sync() site(s).")
