import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np


def compute_xyaxes(cam_pos: np.ndarray, target: np.ndarray) -> str:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    z_cam = -fwd                              # MuJoCo cameras look along -Z
    up_ref = np.array([0.0, 0.0, 1.0])        # Keep vehicle +Z upright
    x_cam = np.cross(fwd, up_ref)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    return (
        f"{x_cam[0]:.6f} {x_cam[1]:.6f} {x_cam[2]:.6f} "
        f"{y_cam[0]:.6f} {y_cam[1]:.6f} {y_cam[2]:.6f}"
    )


# Flush hull-mounted SpaceX-style aft skirt camera:
# R = sqrt(0.140^2 + 0.140^2) = 0.198 m (2.3 cm off the 0.175 m hull skin),
# angled 70.2 deg downward along the skirt across the Raptor bell & nozzle exit.
eng_pos = np.array([0.140, -0.140, -0.50])
eng_target = np.array([0.035, -0.035, -0.86])
eng_xyaxes = compute_xyaxes(eng_pos, eng_target)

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
    engine_cam.set("fovy", "88")

    ET.indent(tree, space="  ")
    tree.write(xp, encoding="unicode")
    print(f"[OK] {xp}: 'engine_cam' mounted flush on aft skirt (R=0.198m, 70.2 deg down, fovy=88).")

world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
cam_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(m.ncam)]
print(f"[OK] Compiled {world_xml} cleanly. Cameras ({m.ncam}): {cam_names}")
