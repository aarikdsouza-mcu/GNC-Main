import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

backup_dir = Path("archive/backups")
backup_dir.mkdir(parents=True, exist_ok=True)

# 1. Fix ground Z-fighting in world_catch.xml
world_path = Path("world_catch.xml")
assert world_path.exists(), "world_catch.xml not found"
shutil.copy2(world_path, backup_dir / "world_catch.xml.bak_zfight")

wtree = ET.parse(world_path)
wroot = wtree.getroot()

# Increase znear to 0.06 m (6x better depth-buffer precision, still clears engine_cam)
vis = wroot.find("visual")
if vis is not None:
    vmap = vis.find("map")
    if vmap is not None:
        vmap.set("znear", "0.06")
        vmap.set("zfar", "12000")

wb = wroot.find("worldbody")
assert wb is not None

# Remove all overlapping flat aesthetic discs/boxes & any stray dark spheres in worldbody
for g in list(wb.findall("geom")):
    gname = g.get("name", "")
    if gname.startswith("aes_"):
        wb.remove(g)
        continue
    if g.get("type") in ("sphere", "ellipsoid"):
        rgba = [float(x) for x in g.get("rgba", "1 1 1 1").split()[:3]]
        if max(rgba) < 0.25:
            print(f"[REMOVED] World dark sphere geom '{gname}' at pos={g.get('pos')}")
            wb.remove(g)

for b in list(wb.findall("body")):
    if b.get("name", "").startswith("aes_"):
        wb.remove(b)

# Re-add clean, well-separated non-overlapping pad props (multi-cm Z separation = zero Z-fighting)
pad_props = [
    dict(name="aes_pad_apron", type="box", pos="1.5 0.0 0.025", size="18.0 14.0 0.025", material="concrete_pad_mat"),
    dict(name="aes_flame_trench", type="box", pos="0.0 0.0 0.055", size="4.2 2.2 0.015", rgba="0.17 0.16 0.15 1"),
    dict(name="aes_road_main", type="box", pos="-40.0 0.0 0.020", size="36.0 2.4 0.020", material="asphalt_mat"),
]
for pp in pad_props:
    pp.update(contype="0", conaffinity="0")
    ET.SubElement(wb, "geom", **pp)

# Draw 50 m and 150 m range rings as crisp capsule segments (no overlapping inner discs!)
for radius, n_seg, tube_r in [(50.0, 48, 0.28), (150.0, 64, 0.55)]:
    for i in range(n_seg):
        a0 = 2.0 * math.pi * i / n_seg
        a1 = 2.0 * math.pi * (i + 1) / n_seg
        x0, y0 = radius * math.cos(a0), radius * math.sin(a0)
        x1, y1 = radius * math.cos(a1), radius * math.sin(a1)
        ET.SubElement(
            wb, "geom",
            name=f"aes_ring_{int(radius)}m_seg_{i}",
            type="capsule",
            fromto=f"{x0:.3f} {y0:.3f} 0.04 {x1:.3f} {y1:.3f} 0.04",
            size=f"{tube_r}",
            rgba="0.85 0.83 0.75 0.35",
            contype="0",
            conaffinity="0",
        )

ET.indent(wtree, space="  ")
wtree.write(world_path, encoding="unicode")
print("[OK] Replaced overlapping ground discs with non-overlapping capsule rings & set znear=0.06.")

# 2. Inspect & remove any stray black ball / marker in front of the ship in ship_starship.xml
ship_path = Path("ship_starship.xml")
if ship_path.exists():
    shutil.copy2(ship_path, backup_dir / "ship_starship.xml.bak_sphere")
    stree = ET.parse(ship_path)
    sroot = stree.getroot()

    keep_spheres = {
        "shock_diamond_1", "shock_diamond_2", "shock_diamond_3",
    }
    for parent in sroot.iter():
        for g in list(parent.findall("geom")):
            gname = g.get("name", "")
            gtype = g.get("type", "")
            if gname in keep_spheres or "corner" in gname or "nose_cone" in gname:
                continue
            if gtype in ("sphere", "ellipsoid"):
                pos = [float(x) for x in g.get("pos", "0 0 0").split()[:3]]
                rgba = [float(x) for x in g.get("rgba", "0.5 0.5 0.5 1").split()[:3]]
                print(f"[REMOVED] Stray sphere/ellipsoid '{gname}' (pos={pos}, rgba={rgba})")
                parent.remove(g)

        # Hide debug sites from default 3D render (still inspectable via Group Enable -> Sites)
        for s in list(parent.findall("site")):
            s.set("group", "3")

    ET.indent(stree, space="  ")
    stree.write(ship_path, encoding="unicode")
    print("[OK] Cleaned ship_starship.xml geoms & moved debug sites to group 3.")

m = mujoco.MjModel.from_xml_path("world_catch.xml")
print(f"[OK] Verified world_catch.xml compiles cleanly (ngeom={m.ngeom}, nsite={m.nsite}).")
