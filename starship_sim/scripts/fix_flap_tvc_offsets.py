import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np

for xml_name in ("ship_starship.xml", "starship_1_20.xml"):
    xp = Path(xml_name)
    if not xp.exists():
        continue
    shutil.copy2(xp, f"{xml_name}.bak_offset")

    tree = ET.parse(xp)
    root = tree.getroot()

    ship_body = None
    for b in root.findall(".//body"):
        if b.get("name") in ("ship42", "starship"):
            ship_body = b
            break
    assert ship_body is not None, f"Main ship body not found in {xml_name}"

    print(f"=== Inspecting {xml_name} BEFORE alignment ===")
    for g in ship_body.findall("geom"):
        print(f"  [Hull Geom] {g.get('name')}: type={g.get('type')} pos={g.get('pos')} fromto={g.get('fromto')} size={g.get('size')}")
    for sub in ship_body.findall(".//body"):
        print(f"  [Sub-Body]  {sub.get('name')}: pos={sub.get('pos')}")
        for g in sub.findall("geom"):
            print(f"    [Geom] {g.get('name')}: type={g.get('type')} pos={g.get('pos')} fromto={g.get('fromto')} size={g.get('size')}")
        for j in sub.findall("joint"):
            print(f"    [Joint] {j.get('name')}: pos={j.get('pos')} axis={j.get('axis')} range={j.get('range')}")

    # 1. Align hull geoms strictly to Z = [0.00, 1.94] m at R = 0.175 m (0.350 m OD)
    for g in ship_body.findall("geom"):
        gname = g.get("name", "")
        gtype = g.get("type", "sphere")
        vals = [float(x) for x in g.get("size", "0.175").split()]

        if any(k in gname for k in ("hull_main", "fuselage", "barrel", "tank", "skirt")):
            if g.get("fromto"):
                g.set("fromto", "0 0 0.00 0 0 1.24")
                g.set("size", "0.175")
            else:
                g.set("pos", "0 0 0.62")
                if gtype in ("cylinder", "capsule"):
                    g.set("size", "0.175 0.62")
                else:
                    g.set("size", "0.175")
        elif any(k in gname for k in ("hull_nose", "nose")):
            if g.get("fromto"):
                g.set("fromto", "0 0 1.24 0 0 1.94")
                g.set("size", "0.175")
            elif gtype == "ellipsoid":
                g.set("pos", "0 0 1.24")
                g.set("size", "0.175 0.175 0.70")
            elif gtype in ("cylinder", "capsule"):
                g.set("pos", "0 0 1.59")
                g.set("size", "0.175 0.35")
            else:
                g.set("size", "0.175")
        elif any(k in gname for k in ("hinge", "fairing", "actuator")):
            # Reposition any external flap/TVC housing geoms attached directly to ship_body
            pvals = [float(x) for x in g.get("pos", "0 0 0").split()]
            if len(pvals) == 3:
                sign_y = -1.0 if pvals[1] < 0 else (1.0 if pvals[1] > 0 else 0.0)
                if pvals[2] > 1.0 or "fwd" in gname:
                    g.set("pos", f"{pvals[0]:.4f} {sign_y * 0.148:.4f} 1.4400")
                elif "tvc" in gname or "gimbal" in gname or abs(pvals[1]) < 0.05:
                    g.set("pos", f"{pvals[0]:.4f} {pvals[1]:.4f} 0.1550")
                else:
                    g.set("pos", f"{pvals[0]:.4f} {sign_y * 0.175:.4f} 0.2000")

    # 2. Align Aft Flaps (Z = 0.20 m, R = 0.175 m), Forward Flaps (Z = 1.44 m, R = 0.148 m), and TVC/Engine (Z = 0.155 m)
    def fix_subtree(body_elem, mode: str, side_sign: float = 1.0):
        bname = body_elem.get("name", "")
        if mode == "aft_flap":
            body_elem.set("pos", f"0 {side_sign * 0.175:.4f} 0.2000")
            for j in body_elem.findall("joint"):
                j.set("pos", "0 0 0")
            for g in body_elem.findall("geom"):
                gtype = g.get("type", "box")
                if gtype == "box":
                    g.set("pos", f"0 {side_sign * 0.095:.4f} 0.0000")
                    g.set("size", "0.175 0.095 0.015")
                else:
                    g.set("pos", "0 0 0")
        elif mode == "fwd_flap":
            body_elem.set("pos", f"0 {side_sign * 0.148:.4f} 1.4400")
            for j in body_elem.findall("joint"):
                j.set("pos", "0 0 0")
            for g in body_elem.findall("geom"):
                gtype = g.get("type", "box")
                if gtype == "box":
                    g.set("pos", f"0 {side_sign * 0.075:.4f} 0.0000")
                    g.set("size", "0.135 0.075 0.015")
                else:
                    g.set("pos", "0 0 0")
        elif mode == "tvc":
            # Outer gimbal ring at Z = 0.155 m; inner nozzle/actuator bodies at local (0,0,0) extending downward
            if "ring" in bname or "gimbal" in bname and "nozzle" not in bname:
                body_elem.set("pos", "0 0 0.1550")
            else:
                body_elem.set("pos", "0 0 0.0000")
            for j in body_elem.findall("joint"):
                j.set("pos", "0 0 0")
            for g in body_elem.findall("geom"):
                gname = g.get("name", "")
                gtype = g.get("type", "cylinder")
                if g.get("fromto"):
                    # Keep nozzle/chamber extending downward from pivot (0 -> -0.175 m, exit at Z = -0.02 m)
                    g.set("fromto", "0 0 0.000 0 0 -0.175")
                elif "plume" in gname:
                    pvals = [float(x) for x in g.get("pos", "0 0 -0.45").split()]
                    if pvals[2] > -0.18:
                        g.set("pos", "0 0 -0.45")
                else:
                    pvals = [float(x) for x in g.get("pos", "0 0 -0.08").split()]
                    # Ensure engine/nozzle/actuator geoms sit at or below pivot (z_local <= 0)
                    z_loc = pvals[2] if pvals[2] <= 0.0 else -0.085
                    g.set("pos", f"{pvals[0]:.4f} {pvals[1]:.4f} {z_loc:.4f}")
            for s in body_elem.findall("site"):
                svals = [float(x) for x in s.get("pos", "0 0 -0.175").split()]
                if svals[2] > 0.0:
                    s.set("pos", f"{svals[0]:.4f} {svals[1]:.4f} -0.1750")

        for child in body_elem.findall("body"):
            fix_subtree(child, mode, side_sign)

    for sub in ship_body.findall("body"):
        sname = sub.get("name", "")
        pvals = [float(x) for x in sub.get("pos", "0 0 0").split()]
        side = -1.0 if ("right" in sname or (len(pvals) >= 2 and pvals[1] < 0)) else 1.0
        if "flap_aft" in sname:
            fix_subtree(sub, "aft_flap", side)
        elif "flap_fwd" in sname:
            fix_subtree(sub, "fwd_flap", side)
        elif "tvc" in sname or "gimbal" in sname or "nozzle" in sname or "engine" in sname:
            fix_subtree(sub, "tvc", 1.0)

    ET.indent(tree, space="  ")
    tree.write(xp, encoding="unicode")
    print(f"[OK] Aligned hull, aft flaps (Z=0.20m), fwd flaps (Z=1.44m), and TVC/nozzle (Z=0.155m) in {xml_name}.")

# 3. Verify MuJoCo model compilation & 5-step numerical stability
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
for step in range(5):
    mujoco.mj_step(m, d)
    assert np.all(np.isfinite(d.qacc)), f"Non-finite qacc at step {step}"
print(f"[OK] MuJoCo verified stable (nq={m.nq}, nv={m.nv}, nu={m.nu}).")
