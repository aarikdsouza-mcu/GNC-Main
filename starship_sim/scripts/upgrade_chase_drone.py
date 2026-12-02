import ast
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

backup_dir = Path("archive/backups")
backup_dir.mkdir(parents=True, exist_ok=True)

# 1. Convert cam_drone_chase in world_catch.xml into a child of a mocap drone body
world_path = Path("world_catch.xml")
assert world_path.exists(), "world_catch.xml not found in current directory"
shutil.copy2(world_path, backup_dir / "world_catch.xml.bak_drone")

tree = ET.parse(world_path)
root = tree.getroot()
worldbody = root.find("worldbody")
assert worldbody is not None, "worldbody missing in world_catch.xml"

# Remove any existing cam_drone_chase or old drone_chase_body
for parent in root.iter():
    for cam in list(parent.findall("camera")):
        if cam.get("name") == "cam_drone_chase":
            parent.remove(cam)
    for body in list(parent.findall("body")):
        if body.get("name") in ("drone_chase_body", "chase_drone"):
            parent.remove(body)

drone_body = ET.SubElement(
    worldbody,
    "body",
    name="drone_chase_body",
    mocap="true",
    pos="14.3 -7.4 1594.7",
)
ET.SubElement(
    drone_body,
    "camera",
    name="cam_drone_chase",
    mode="fixed",
    pos="0 0 0",
    quat="1 0 0 0",
    fovy="54",
)

ET.indent(tree, space="  ")
tree.write(world_path, encoding="unicode")
print("[OK] Added mocap 'drone_chase_body' + 'cam_drone_chase' (fovy=54) to world_catch.xml.")

# 2. Wire critically-damped 3D drone pursuit controller into gnc_catch_sim.py
sim_path = Path("gnc_catch_sim.py")
code = sim_path.read_text()
shutil.copy2(sim_path, backup_dir / "gnc_catch_sim.py.bak_drone")

# Clean any prior drone controller block or calls
code = re.sub(
    r"(?s)_DRONE_STATE\s*=\s*\{.*?\ndef _update_chase_drone\([^\n]*\)\s*->\s*None:.*?(?=\ndef [a-zA-Z_])",
    "",
    code,
)
code = re.sub(r"^[ \t]*_reset_chase_drone\(\)\s*\n", "", code, flags=re.M)
code = re.sub(r"^[ \t]*_update_chase_drone\(model,\s*data(?:,\s*[^)]+)?\)\s*\n", "", code, flags=re.M)

drone_block = '''_DRONE_STATE = {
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
'''

assert "def run_episode(" in code, "Could not locate run_episode in gnc_catch_sim.py"
code = code.replace("def run_episode(", drone_block + "\n\ndef run_episode(", 1)

# Reset drone state at the start of every episode via AST
tree_py = ast.parse(code)
run_ep = next(
    (n for n in tree_py.body if isinstance(n, ast.FunctionDef) and n.name == "run_episode"),
    None,
)
assert run_ep is not None
first_stmt = run_ep.body[0]
if (
    isinstance(first_stmt, ast.Expr)
    and isinstance(first_stmt.value, ast.Constant)
    and isinstance(first_stmt.value.value, str)
    and len(run_ep.body) > 1
):
    first_stmt = run_ep.body[1]

lines = code.splitlines(keepends=True)
indent = " " * first_stmt.col_offset
lines.insert(first_stmt.lineno - 1, f"{indent}_reset_chase_drone()\n")
code = "".join(lines)

# Update drone pose right before every physics step and before viewer.sync()
code, n_step = re.subn(
    r"^([ \t]*)(mujoco\.mj_step\(\s*model\s*,\s*data\s*\))",
    r"\1_update_chase_drone(model, data)\n\1\2",
    code,
    flags=re.M,
)
code, n_sync = re.subn(
    r"^([ \t]*)(viewer\.sync\(\))",
    r"\1_update_chase_drone(_HUD_MODEL, _HUD_DATA)\n\1\2",
    code,
    flags=re.M,
)

ast.parse(code)
sim_path.write_text(code)

m = mujoco.MjModel.from_xml_path("world_catch.xml")
print(f"[OK] Hooked _update_chase_drone across {n_step} step(s) and {n_sync} sync(s) (nmocap={m.nmocap}, ncam={m.ncam}).")
