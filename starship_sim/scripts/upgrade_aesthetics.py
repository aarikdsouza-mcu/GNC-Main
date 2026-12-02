import ast
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

backup_dir = Path("archive/backups")
backup_dir.mkdir(parents=True, exist_ok=True)

# 1. Upgrade world_catch.xml (skybox, 3-point golden-hour lighting, fog, Starbase pad & range rings)
world_path = Path("world_catch.xml")
assert world_path.exists(), "world_catch.xml not found"
shutil.copy2(world_path, backup_dir / "world_catch.xml.bak_aes")

wtree = ET.parse(world_path)
wroot = wtree.getroot()

vis = wroot.find("visual")
if vis is None:
    vis = ET.SubElement(wroot, "visual")

glob = vis.find("global")
if glob is None:
    glob = ET.SubElement(vis, "global")
glob.set("offwidth", "1920")
glob.set("offheight", "1080")

qual = vis.find("quality")
if qual is None:
    qual = ET.SubElement(vis, "quality")
qual.set("shadowsize", "4096")
qual.set("offsamples", "4")

vmap = vis.find("map")
if vmap is None:
    vmap = ET.SubElement(vis, "map")
vmap.set("znear", "0.01")
vmap.set("zfar", "15000")
vmap.set("fogstart", "450")
vmap.set("fogend", "6500")

vrgba = vis.find("rgba")
if vrgba is None:
    vrgba = ET.SubElement(vis, "rgba")
vrgba.set("fog", "0.72 0.80 0.88 1")
vrgba.set("haze", "0.72 0.80 0.88 1")

asset = wroot.find("asset")
if asset is None:
    asset = ET.SubElement(wroot, "asset")

# Remove old skybox/ground textures if re-running
for tex in list(asset.findall("texture")):
    if tex.get("type") == "skybox" or tex.get("name") in ("starbase_sky", "coastal_terrain", "grid"):
        asset.remove(tex)

ET.SubElement(
    asset, "texture",
    name="starbase_sky", type="skybox", builtin="gradient",
    rgb1="0.24 0.46 0.76", rgb2="0.88 0.85 0.80", width="512", height="512",
)
ET.SubElement(
    asset, "texture",
    name="coastal_terrain", type="2d", builtin="checker",
    rgb1="0.25 0.28 0.22", rgb2="0.29 0.32 0.25", width="512", height="512",
)

for mat in list(asset.findall("material")):
    if mat.get("name") in ("ground_mat", "concrete_pad_mat", "asphalt_mat", "cryo_tank_mat", "water_gulf_mat", "ring_marker_mat"):
        asset.remove(mat)

ET.SubElement(asset, "material", name="ground_mat", texture="coastal_terrain", texrepeat="1000 1000", reflectance="0.03", specular="0.04", shininess="0.1")
ET.SubElement(asset, "material", name="concrete_pad_mat", rgba="0.56 0.55 0.52 1", specular="0.12", shininess="0.2", reflectance="0.04")
ET.SubElement(asset, "material", name="asphalt_mat", rgba="0.15 0.16 0.18 1", specular="0.10", shininess="0.2", reflectance="0.03")
ET.SubElement(asset, "material", name="cryo_tank_mat", rgba="0.93 0.95 0.97 1", specular="0.50", shininess="0.65", reflectance="0.14")
ET.SubElement(asset, "material", name="water_gulf_mat", rgba="0.11 0.34 0.49 1", specular="0.80", shininess="0.88", reflectance="0.32")
ET.SubElement(asset, "material", name="ring_marker_mat", rgba="0.85 0.82 0.72 0.45", specular="0.0", shininess="0.0")

wb = wroot.find("worldbody")
assert wb is not None, "worldbody not found in world_catch.xml"

# Replace existing world lights with balanced 3-point golden-hour rig
for lt in list(wb.findall("light")):
    wb.remove(lt)

wb.insert(0, ET.Element(
    "light", name="sun_key", directional="true",
    pos="180 -220 260", dir="-0.55 0.65 -0.52",
    diffuse="1.00 0.93 0.82", specular="0.90 0.85 0.75",
    ambient="0.20 0.23 0.28", castshadow="true",
))
wb.insert(1, ET.Element(
    "light", name="sky_fill", directional="true",
    pos="-160 190 210", dir="0.50 -0.60 -0.62",
    diffuse="0.30 0.40 0.55", specular="0.12 0.18 0.25",
    castshadow="false",
))
wb.insert(2, ET.Element(
    "light", name="ground_bounce", directional="true",
    pos="0 0 -10", dir="0 0 1",
    diffuse="0.15 0.14 0.12", specular="0.0 0.0 0.0",
    castshadow="false",
))

# Remove previous aesthetic props if re-running
for g in list(wb.findall("geom")):
    if g.get("name", "").startswith("aes_"):
        wb.remove(g)
for b in list(wb.findall("body")):
    if b.get("name", "").startswith("aes_"):
        wb.remove(b)

# Starbase launch complex & coastal environment (strictly non-colliding: contype=0 conaffinity=0)
env_geoms = [
    # Concrete pad apron & flame trench under tower
    dict(name="aes_pad_apron", type="box", pos="2.0 0.0 0.004", size="22.0 18.0 0.004", material="concrete_pad_mat"),
    dict(name="aes_flame_trench", type="box", pos="0.0 0.0 0.009", size="4.5 2.4 0.003", rgba="0.18 0.17 0.16 1"),
    # Access roads
    dict(name="aes_road_main", type="box", pos="-45.0 0.0 0.003", size="42.0 2.6 0.003", material="asphalt_mat"),
    dict(name="aes_road_divert", type="box", pos="12.0 -14.0 0.003", size="2.2 14.0 0.003", material="asphalt_mat"),
    # Concentric range rings for freefall depth perception (50 m, 150 m, 350 m)
    dict(name="aes_ring_50m", type="cylinder", pos="0 0 0.002", size="50.0 0.001", rgba="0.82 0.80 0.72 0.22"),
    dict(name="aes_ring_50m_inner", type="cylinder", pos="0 0 0.0025", size="49.3 0.001", material="ground_mat"),
    dict(name="aes_ring_150m", type="cylinder", pos="0 0 0.002", size="150.0 0.001", rgba="0.82 0.80 0.72 0.20"),
    dict(name="aes_ring_150m_inner", type="cylinder", pos="0 0 0.0025", size="148.8 0.001", material="ground_mat"),
    dict(name="aes_ring_350m", type="cylinder", pos="0 0 0.002", size="350.0 0.001", rgba="0.82 0.80 0.72 0.18"),
    dict(name="aes_ring_350m_inner", type="cylinder", pos="0 0 0.0025", size="348.0 0.001", material="ground_mat"),
    # Gulf coastline & beach strip 420 m east (+X)
    dict(name="aes_beach_sand", type="box", pos="410.0 0.0 0.002", size="35.0 4500.0 0.002", rgba="0.76 0.70 0.56 1"),
    dict(name="aes_gulf_water", type="box", pos="2650.0 0.0 0.003", size="2200.0 4800.0 0.003", material="water_gulf_mat"),
]
for eg in env_geoms:
    eg.update(contype="0", conaffinity="0")
    ET.SubElement(wb, "geom", **eg)

# Propellant tank farm (6 vertical cryo tanks + berm wall at X=-26m, Y=24m)
tank_farm = ET.SubElement(wb, "body", name="aes_tank_farm", pos="-26.0 24.0 0.0")
ET.SubElement(tank_farm, "geom", name="aes_tank_pad", type="box", pos="0 0 0.01", size="11.0 8.5 0.01", material="concrete_pad_mat", contype="0", conaffinity="0")
for idx, (tx, ty) in enumerate([(-6.5, -3.8), (0.0, -3.8), (6.5, -3.8), (-6.5, 3.8), (0.0, 3.8), (6.5, 3.8)]):
    ET.SubElement(
        tank_farm, "geom", name=f"aes_cryo_tank_{idx}", type="cylinder",
        pos=f"{tx} {ty} 4.2", size="1.45 4.2", material="cryo_tank_mat", contype="0", conaffinity="0",
    )
    ET.SubElement(
        tank_farm, "geom", name=f"aes_cryo_dome_{idx}", type="sphere",
        pos=f"{tx} {ty} 8.4", size="1.45", material="cryo_tank_mat", contype="0", conaffinity="0",
    )

ET.indent(wtree, space="  ")
wtree.write(world_path, encoding="unicode")
print("[OK] Upgraded world_catch.xml with coastal skybox, golden-hour lighting, fog & Starbase complex.")

# 2. Upgrade ship_starship.xml (stainless steel vs TPS tile materials + Raptor plume point light)
ship_path = Path("ship_starship.xml")
if ship_path.exists():
    shutil.copy2(ship_path, backup_dir / "ship_starship.xml.bak_aes")
    stree = ET.parse(ship_path)
    sroot = stree.getroot()

    sasset = sroot.find("asset")
    if sasset is None:
        sasset = ET.SubElement(sroot, "asset")
    for m in list(sasset.findall("material")):
        if m.get("name") in ("stainless_steel_mat", "tps_tile_mat"):
            sasset.remove(m)
    ET.SubElement(sasset, "material", name="stainless_steel_mat", rgba="0.80 0.83 0.87 1", specular="0.90", shininess="0.92", reflectance="0.28")
    ET.SubElement(sasset, "material", name="tps_tile_mat", rgba="0.11 0.11 0.12 1", specular="0.06", shininess="0.12", reflectance="0.01")

    for g in sroot.findall(".//geom"):
        gname = g.get("name", "")
        if any(k in gname for k in ("hull_steel", "nose_cone_steel", "flap_fwd_left_core", "flap_fwd_right_core", "flap_aft_left_core", "flap_aft_right_core")):
            g.set("material", "stainless_steel_mat")
        elif any(k in gname for k in ("hull_tps", "nose_cone_tps")):
            g.set("material", "tps_tile_mat")

    ship_body = None
    for b in sroot.findall(".//body"):
        if b.get("name") in ("ship42", "starship"):
            ship_body = b
            break
    if ship_body is not None:
        for lt in list(ship_body.findall("light")):
            if lt.get("name") == "raptor_plume_light":
                ship_body.remove(lt)
        ET.SubElement(
            ship_body, "light", name="raptor_plume_light", mode="track",
            pos="0 0 -0.45", dir="0 0 -1",
            diffuse="0.0 0.0 0.0", specular="0.0 0.0 0.0",
            attenuation="1.0 0.06 0.012", castshadow="false",
        )

    ET.indent(stree, space="  ")
    stree.write(ship_path, encoding="unicode")
    print("[OK] Upgraded ship_starship.xml with PBR stainless-steel/TPS materials & Raptor plume light.")

# 3. Modulate Raptor plume ground-glow light in gnc_catch_sim.py
sim_path = Path("gnc_catch_sim.py")
if sim_path.exists():
    code = sim_path.read_text()
    if "_PLUME_LIGHT_ID" not in code:
        plume_helper = '''_PLUME_LIGHT_ID = None


def _update_plume_glow(model, data):
    global _PLUME_LIGHT_ID
    if _PLUME_LIGHT_ID is None:
        _PLUME_LIGHT_ID = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "raptor_plume_light")
    if _PLUME_LIGHT_ID >= 0:
        # Scale warm orange ground-glow with main engine thrust (act 2 or max thrust actuator)
        thr = 0.0
        for aid in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid) or ""
            if "thrust" in aname or "main" in aname:
                thr = max(thr, float(data.ctrl[aid]) / 420.0)
                break
        thr = max(0.0, min(1.2, thr))
        model.light_diffuse[_PLUME_LIGHT_ID] = [1.8 * thr, 0.85 * thr, 0.28 * thr]
        model.light_specular[_PLUME_LIGHT_ID] = [1.2 * thr, 0.60 * thr, 0.20 * thr]


'''
        code = code.replace("def _launch_mujoco_viewer(", plume_helper + "def _launch_mujoco_viewer(", 1)
        code = code.replace("viewer.sync()", "_update_plume_glow(model, data); viewer.sync()")
        ast.parse(code)
        sim_path.write_text(code)
        print("[OK] Hooked dynamic Raptor plume ground-glow into gnc_catch_sim.py.")

m = mujoco.MjModel.from_xml_path("world_catch.xml")
print(f"[OK] Verified world_catch.xml compiles cleanly (nlight={m.nlight}, ngeom={m.ngeom}).")
