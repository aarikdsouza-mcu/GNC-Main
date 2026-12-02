import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np

# 1. Fix Camera Mode HUD in gnc_catch_sim.py (pass list of tuples to viewer.set_texts)
sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

fixed_hud = '''_HUD_WARNED = False


def _update_camera_hud(model, viewer) -> None:
    global _HUD_WARNED
    if viewer is None:
        return
    try:
        cam = viewer.cam
        ctype = int(cam.type)
        if ctype == int(mujoco.mjtCamera.mjCAMERA_FIXED):
            cid = int(cam.fixedcamid)
            cname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid) or f"cam_{cid}"
            cam_label = f"FIXED [{cid}]: {cname}"
        elif ctype == int(mujoco.mjtCamera.mjCAMERA_TRACKING):
            bid = int(cam.trackbodyid)
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            cam_label = f"TRACKING: {bname}"
        else:
            cam_label = "FREE (Orbit / Pan)"

        viewer.set_texts([
            (
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "CAMERA",
                cam_label,
            )
        ])
    except Exception as exc:
        if not _HUD_WARNED:
            print(f"[HUD WARNING] {exc}")
            _HUD_WARNED = True


'''

sim_code, n_hud = re.subn(
    r"(?s)(?:_HUD_WARNED\s*=\s*False\s*\n+)?def _update_camera_hud\(model, viewer\) -> None:.*?(?=def _on_viewer_key\()",
    fixed_hud,
    sim_code,
    count=1,
)
assert n_hud == 1, "Could not locate _update_camera_hud in gnc_catch_sim.py"

ast.parse(sim_code)
sim_path.write_text(sim_code)
print("[OK] Fixed _update_camera_hud list-of-tuples overlay in gnc_catch_sim.py.")

# 2. Aim engine_cam at the Raptor bell (0, 0, -0.73 m) angled ~41.4 deg downward
cam_pos = np.array([0.22, -0.14, -0.50])   # 45 mm outboard of 0.175 m skirt, 31 cm above exit lip
target = np.array([0.00, 0.00, -0.73])    # Center of gimbaled Raptor bell
fwd = target - cam_pos
fwd /= np.linalg.norm(fwd)
z_cam = -fwd                              # MuJoCo cameras look along -Z
up_ref = np.array([0.0, 0.0, 1.0])        # Keep vehicle +Z upright
x_cam = np.cross(fwd, up_ref)
x_cam /= np.linalg.norm(x_cam)
y_cam = np.cross(z_cam, x_cam)
xyaxes_str = (
    f"{x_cam[0]:.6f} {x_cam[1]:.6f} {x_cam[2]:.6f} "
    f"{y_cam[0]:.6f} {y_cam[1]:.6f} {y_cam[2]:.6f}"
)

for xml_name in ("ship_starship.xml", "starship_1_20.xml"):
    xp = Path(xml_name)
    if not xp.exists():
        continue
    tree = ET.parse(xp)
    root = tree.getroot()

    ship_body = None
    for b in root.findall(".//body"):
        if b.get("name") in ("ship42", "starship"):
            ship_body = b
            break
    assert ship_body is not None, f"Main ship body not found in {xml_name}"

    # Find existing engine/bell camera or create one attached to ship42
    engine_cam = None
    for parent in root.iter():
        for cam in list(parent.findall("camera")):
            cname = cam.get("name", "")
            if any(k in cname.lower() for k in ("engine", "bell", "raptor", "nozzle")):
                if parent is not ship_body:
                    parent.remove(cam)
                    ship_body.append(cam)
                engine_cam = cam
                break
        if engine_cam is not None:
            break

    if engine_cam is None:
        engine_cam = ET.SubElement(ship_body, "camera", name="engine_cam")

    for attr in ("quat", "euler", "axisangle", "target"):
        engine_cam.attrib.pop(attr, None)
    engine_cam.set("mode", "fixed")
    engine_cam.set("pos", f"{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}")
    engine_cam.set("xyaxes", xyaxes_str)
    engine_cam.set("fovy", "58")

    ET.indent(tree, space="  ")
    tree.write(xp, encoding="unicode")
    print(f"[OK] {xp}: '{engine_cam.get('name')}' aimed at Raptor bell (Z=-0.73m), angled 41.4 deg downward.")

# 3. Verify MuJoCo model compilation and print available cameras
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
cam_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
print(f"[OK] Compiled {world_xml} cleanly. Cameras ({m.ncam}): {cam_names}")
