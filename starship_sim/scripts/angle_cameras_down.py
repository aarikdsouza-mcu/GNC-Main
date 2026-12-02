import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np


def _quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _xyaxes_to_rotmat(xyaxes: np.ndarray) -> np.ndarray:
    x = xyaxes[:3] / np.linalg.norm(xyaxes[:3])
    y = xyaxes[3:6] - np.dot(xyaxes[3:6], x) * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


def _rotmat_to_xyaxes_str(R: np.ndarray) -> str:
    x, y = R[:, 0], R[:, 1]
    return f"{x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {y[0]:.6f} {y[1]:.6f} {y[2]:.6f}"


def _pitch_cam_down_deg(R: np.ndarray, deg: float) -> np.ndarray:
    """Pitch camera look axis (-Z_cam) downward toward -Y_cam around local +X_cam."""
    a = np.deg2rad(deg)
    ca, sa = np.cos(a), np.sin(a)
    x_new = R[:, 0]
    y_new = -sa * R[:, 2] + ca * R[:, 1]
    z_new = ca * R[:, 2] + sa * R[:, 1]
    return np.column_stack([x_new, y_new, z_new])


def _look_at_xyaxes_str(cam_pos: np.ndarray, target: np.ndarray) -> str:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    z_cam = -fwd
    up_ref = np.array([0.0, 0.0, 1.0])
    x_cam = np.cross(fwd, up_ref)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    return _rotmat_to_xyaxes_str(np.column_stack([x_cam, y_cam, z_cam]))


# Load current model to read exact compiled camera orientations
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
model = mujoco.MjModel.from_xml_path(world_xml)

compiled_cam_R = {}
compiled_cam_pos = {}
for cid in range(model.ncam):
    cname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cid)
    if cname:
        compiled_cam_R[cname] = _quat_to_rotmat_wxyz(model.cam_quat[cid])
        compiled_cam_pos[cname] = model.cam_pos[cid].copy()

updated = []
for xp in sorted(Path(".").glob("*.xml")):
    tree = ET.parse(xp)
    root = tree.getroot()
    changed = False

    for cam in root.findall(".//camera"):
        cname = cam.get("name", "")
        clower = cname.lower()

        # 1. Angle forward/aft flap cameras down by 14 deg in their viewport
        if "flap" in clower and cname in compiled_cam_R:
            R_cur = (
                _xyaxes_to_rotmat(np.fromstring(cam.get("xyaxes"), sep=" "))
                if cam.get("xyaxes")
                else compiled_cam_R[cname]
            )
            R_new = _pitch_cam_down_deg(R_cur, deg=14.0)
            for attr in ("quat", "euler", "axisangle", "target"):
                cam.attrib.pop(attr, None)
            cam.set("xyaxes", _rotmat_to_xyaxes_str(R_new))
            changed = True
            updated.append(f"{xp.name}: {cname} pitched -14.0 deg down")

        # 2. Angle follow / chase cameras steeper downward
        elif any(k in clower for k in ("chase", "follow")):
            mode = cam.get("mode", "fixed")
            if cname == "chase_cam":
                pos = np.array([2.20, -2.50, 1.15])
                target = np.array([0.00, 0.00, -0.35])
                for attr in ("quat", "euler", "axisangle", "target"):
                    cam.attrib.pop(attr, None)
                cam.set("mode", "track")
                cam.set("pos", f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}")
                cam.set("xyaxes", _look_at_xyaxes_str(pos, target))
                changed = True
                updated.append(f"{xp.name}: {cname} raised to z=1.15m & pitched -24.2 deg down")
            elif mode in ("targetbody", "targetbodycom"):
                pos = np.fromstring(cam.get("pos", "0 0 0"), sep=" ")
                if pos.size == 3:
                    pos[2] += 0.85
                    cam.set("pos", f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}")
                    changed = True
                    updated.append(f"{xp.name}: {cname} (targetbody) raised +0.85m for steeper downward angle")
            elif cname in compiled_cam_R:
                pos = np.fromstring(cam.get("pos", "0 0 0"), sep=" ")
                if pos.size == 3:
                    pos[2] += 0.45
                    cam.set("pos", f"{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}")
                R_cur = (
                    _xyaxes_to_rotmat(np.fromstring(cam.get("xyaxes"), sep=" "))
                    if cam.get("xyaxes")
                    else compiled_cam_R[cname]
                )
                R_new = _pitch_cam_down_deg(R_cur, deg=12.0)
                for attr in ("quat", "euler", "axisangle", "target"):
                    cam.attrib.pop(attr, None)
                cam.set("xyaxes", _rotmat_to_xyaxes_str(R_new))
                changed = True
                updated.append(f"{xp.name}: {cname} raised +0.45m & pitched -12.0 deg down")

    if changed:
        shutil.copy2(xp, f"{xp}.bak_cam")
        ET.indent(tree, space="  ")
        tree.write(xp, encoding="unicode")

# Verify clean compilation
m_check = mujoco.MjModel.from_xml_path(world_xml)
for line in updated:
    print(f"[OK] {line}")
print(f"[OK] Verified {world_xml} compiles cleanly ({m_check.ncam} cameras).")
