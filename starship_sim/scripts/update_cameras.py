import ast
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np


def compute_xyaxes(cam_pos: np.ndarray, target: np.ndarray) -> str:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    z_cam = -fwd                              # MuJoCo cameras look along -Z
    up_ref = np.array([0.0, 0.0, 1.0])        # Keep +Z upright
    x_cam = np.cross(fwd, up_ref)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    return (
        f"{x_cam[0]:.6f} {x_cam[1]:.6f} {x_cam[2]:.6f} "
        f"{y_cam[0]:.6f} {y_cam[1]:.6f} {y_cam[2]:.6f}"
    )


# 1. Zoomed-out engine_cam (0.74 m from bell, 36.8 deg downward angle, 68 deg FOV)
eng_pos = np.array([0.48, -0.34, -0.32])
eng_target = np.array([0.00, 0.00, -0.76])
eng_xyaxes = compute_xyaxes(eng_pos, eng_target)

# 2. Video-game style third-person chase_cam (mode="track" moves with ship, keeps horizon level)
chase_pos = np.array([2.20, -2.50, 0.55])
chase_target = np.array([0.00, 0.00, -0.10])
chase_xyaxes = compute_xyaxes(chase_pos, chase_target)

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

    # Update engine_cam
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
    engine_cam.set("pos", f"{eng_pos[0]:.4f} {eng_pos[1]:.4f} {eng_pos[2]:.4f}")
    engine_cam.set("xyaxes", eng_xyaxes)
    engine_cam.set("fovy", "68")

    # Add or update chase_cam (floating next to ship and tracking its translation)
    chase_cam = None
    for parent in root.iter():
        for cam in list(parent.findall("camera")):
            if cam.get("name") == "chase_cam":
                if parent is not ship_body:
                    parent.remove(cam)
                    ship_body.append(cam)
                chase_cam = cam
                break
        if chase_cam is not None:
            break

    if chase_cam is None:
        chase_cam = ET.SubElement(ship_body, "camera", name="chase_cam")

    for attr in ("quat", "euler", "axisangle", "target"):
        chase_cam.attrib.pop(attr, None)
    chase_cam.set("mode", "track")
    chase_cam.set("pos", f"{chase_pos[0]:.4f} {chase_pos[1]:.4f} {chase_pos[2]:.4f}")
    chase_cam.set("xyaxes", chase_xyaxes)
    chase_cam.set("fovy", "52")

    ET.indent(tree, space="  ")
    tree.write(xp, encoding="unicode")
    print(f"[OK] {xp}: Updated zoomed-out 'engine_cam' and added 'chase_cam' (mode=track).")

# 3. Polish HUD camera label in gnc_catch_sim.py
sim_path = Path("gnc_catch_sim.py")
if sim_path.exists():
    sim_code = sim_path.read_text()
    sim_code = sim_code.replace('cam_label = f"FIXED [{cid}]: {cname}"', 'cam_label = f"CAM [{cid}]: {cname}"')
    ast.parse(sim_code)
    sim_path.write_text(sim_code)

# 4. Verify compilation & list camera indices
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
cam_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
print(f"[OK] Compiled {world_xml} cleanly. Cameras ({m.ncam}): {cam_names}")
