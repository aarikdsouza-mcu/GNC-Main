import ast
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np

# 1. Restore pre-offset XML backup if present, then align all bodies/geoms to CoG-centered frame (Z in [-0.8089, +1.1977] m)
rcs_specs = [
    ("rcs_nose_px", "0.175 0 0.7101", "0.7071 0 0.7071 0"),
    ("rcs_nose_nx", "-0.175 0 0.7101", "0.7071 0 -0.7071 0"),
    ("rcs_nose_py", "0 0.175 0.7101", "0.7071 -0.7071 0 0"),
    ("rcs_nose_ny", "0 -0.175 0.7101", "0.7071 0.7071 0 0"),
    ("rcs_aft_roll_px_py", "0.175 0 -0.6281", "0.7071 0.7071 0 0"),
    ("rcs_aft_roll_px_ny", "0.175 0 -0.6281", "0.7071 -0.7071 0 0"),
    ("rcs_aft_roll_nx_py", "-0.175 0 -0.6281", "0.7071 0.7071 0 0"),
    ("rcs_aft_roll_nx_ny", "-0.175 0 -0.6281", "0.7071 -0.7071 0 0"),
]

for xml_name in ("ship_starship.xml", "starship_1_20.xml"):
    xp = Path(xml_name)
    if not xp.exists():
        continue
    bak = Path(f"{xml_name}.bak_offset")
    if bak.exists():
        shutil.copy2(bak, xp)

    tree = ET.parse(xp)
    root = tree.getroot()

    ship_body = None
    for b in root.findall(".//body"):
        if b.get("name") in ("ship42", "starship"):
            ship_body = b
            break
    assert ship_body is not None, f"Main ship body not found in {xml_name}"

    # Parent CoG at body origin (0, 0, 0)
    iner = ship_body.find("inertial")
    if iner is not None:
        iner.set("pos", "0 0 0")
        iner.set("mass", "25.20")
        iner.set("diaginertia", "5.572 5.572 0.317")

    # Restore exact CoG-centered hull cylinder & nosecone ellipsoid (Z = -0.8089 to +1.1977 m, R = 0.175 m)
    for g in ship_body.findall("geom"):
        gname = g.get("name", "")
        if gname == "hull_steel":
            g.set("pos", "0.0 0.0 0.0078")
            g.set("size", "0.175 0.8167")
        elif gname == "hull_tps":
            g.set("pos", "0.0062 0.0 0.0078")
            g.set("size", "0.1734 0.8151")
        elif gname == "nose_cone_steel":
            g.set("pos", "0.0 0.0 0.8244")
            g.set("size", "0.175 0.175 0.3733")
        elif gname == "nose_cone_tps":
            g.set("pos", "0.0047 0.0 0.8244")
            g.set("size", "0.175 0.175 0.3718")

    # Align flaps, TVC gimbal mount, raptor bell, and exhaust plume to CoG-centered hull
    for sub in ship_body.findall(".//body"):
        bname = sub.get("name", "")
        if bname == "flap_aft_left":
            sub.set("pos", "0 0.175 -0.5200")
        elif bname == "flap_aft_right":
            sub.set("pos", "0 -0.175 -0.5200")
        elif bname == "flap_fwd_left":
            sub.set("pos", "0 0.145 0.6200")
        elif bname == "flap_fwd_right":
            sub.set("pos", "0 -0.145 0.6200")
        elif bname == "tvc_gimbal_mount":
            # Cardan pivot 155 mm above aft skirt base (-0.8089 + 0.155 = -0.6539 m)
            sub.set("pos", "0 0 -0.6539")
            for g in sub.findall("geom"):
                if g.get("name") == "raptor_bell":
                    g.set("pos", "0 0 -0.0467")
        elif bname == "exhaust_plume":
            # Starts cleanly at the nozzle exit lip (Z_body = -0.8106 m)
            sub.set("pos", "0 0 -0.1567")
            for g in sub.findall("geom"):
                gname = g.get("name", "")
                if gname == "plume_outer":
                    g.set("pos", "0 0 -0.7389")
                elif gname == "plume_core":
                    g.set("pos", "0 0 -0.4278")
                elif gname == "shock_diamond_1":
                    g.set("pos", "0 0 -0.1944")
                elif gname == "shock_diamond_2":
                    g.set("pos", "0 0 -0.4278")
                elif gname == "shock_diamond_3":
                    g.set("pos", "0 0 -0.6611")

    # Re-center 8x6N RCS sites to Z = +0.7101 m (fwd) and Z = -0.6281 m (aft) at R = 0.175 m
    for s in list(ship_body.findall("site")):
        if s.get("name", "").startswith("rcs_"):
            ship_body.remove(s)
    for sname, spos, squat in rcs_specs:
        ET.SubElement(ship_body, "site", name=sname, pos=spos, quat=squat, size="0.015", rgba="0.2 0.8 1 0.9")

    ET.indent(tree, space="  ")
    tree.write(xp, encoding="unicode")
    print(f"[OK] {xp}: Flaps, TVC bell/plume, and RCS aligned to CoG-centered hull (Z in [-0.809, +1.198] m).")

# 2. Add Camera Mode HUD overlay to gnc_catch_sim.py
sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

hud_helper = '''def _update_camera_hud(model, viewer) -> None:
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

        if hasattr(viewer, "set_texts"):
            viewer.set_texts((
                mujoco.mjtFontScale.mjFONTSCALE_150,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                "CAMERA",
                cam_label,
            ))
    except Exception:
        pass


'''

if "def _update_camera_hud(" not in sim_code:
    assert "def _on_viewer_key(" in sim_code, "Could not locate _on_viewer_key in gnc_catch_sim.py"
    sim_code = sim_code.replace("def _on_viewer_key(", hud_helper + "def _on_viewer_key(", 1)

if "_update_camera_hud(model, viewer)" not in sim_code:
    sim_code, n_sync = re.subn(
        r"^([ \t]*)viewer\.sync\(\)",
        r"\1_update_camera_hud(model, viewer)\n\1viewer.sync()",
        sim_code,
        flags=re.M,
    )
    assert n_sync >= 1, "Could not find viewer.sync() in gnc_catch_sim.py"

ast.parse(sim_code)
sim_path.write_text(sim_code)
print("[OK] Added top-left CAMERA mode HUD to gnc_catch_sim.py.")

# 3. Verify MuJoCo model compilation & numerical stability
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
for step in range(5):
    mujoco.mj_step(m, d)
    assert np.all(np.isfinite(d.qacc)), f"Non-finite qacc at step {step}"
print(f"[OK] MuJoCo verified stable (nq={m.nq}, nv={m.nv}, nu={m.nu}).")
