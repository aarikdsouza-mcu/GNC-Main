import ast
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

backup_dir = Path("archive/backups")
backup_dir.mkdir(parents=True, exist_ok=True)

# 1. Expand ground plane to 10 km x 10 km (half-extents 5000 m x 5000 m) & set zfar=15000
world_path = Path("world_catch.xml")
assert world_path.exists(), "world_catch.xml not found"
shutil.copy2(world_path, backup_dir / "world_catch.xml.bak_ground")

tree = ET.parse(world_path)
root = tree.getroot()

# Increase far clipping distance so the 10 km ground renders all the way to the horizon
vis = root.find("visual")
if vis is None:
    vis = ET.SubElement(root, "visual")
vmap = vis.find("map")
if vmap is None:
    vmap = ET.SubElement(vis, "map")
vmap.set("znear", "0.01")
vmap.set("zfar", "15000")

# Resize plane geom(s) and keep grid tiles at 10 m x 10 m resolution
ground_mats = set()
for geom in root.findall(".//geom"):
    if geom.get("type") == "plane" or geom.get("name") == "ground":
        geom.set("size", "5000 5000 0.1")
        if geom.get("material"):
            ground_mats.add(geom.get("material"))
        print(f"[OK] Expanded plane geom '{geom.get('name', 'ground')}' -> size='5000 5000 0.1' (10 km x 10 km)")

for mat in root.findall(".//asset/material"):
    if mat.get("name") in ground_mats or "ground" in mat.get("name", "").lower():
        mat.set("texrepeat", "1000 1000")
        print(f"[OK] Updated material '{mat.get('name')}' -> texrepeat='1000 1000' (10 m grid cells)")

ET.indent(tree, space="  ")
tree.write(world_path, encoding="unicode")

# 2. Open MuJoCo's native Left & Right UI panels by default in gnc_catch_sim.py
sim_path = Path("gnc_catch_sim.py")
code = sim_path.read_text()
shutil.copy2(sim_path, backup_dir / "gnc_catch_sim.py.bak_ui")

if "import inspect" not in code:
    code = "import inspect\n" + code

helper_fn = '''def _launch_mujoco_viewer(model, data):
    sig = inspect.signature(mujoco.viewer.launch_passive)
    kwargs = {}
    if "key_callback" in sig.parameters:
        kwargs["key_callback"] = _on_viewer_key
    if "show_left_ui" in sig.parameters:
        kwargs["show_left_ui"] = True
    if "show_right_ui" in sig.parameters:
        kwargs["show_right_ui"] = True
    return mujoco.viewer.launch_passive(model, data, **kwargs)


'''

if "def _launch_mujoco_viewer(" not in code:
    assert "def main(" in code, "Could not locate def main( in gnc_catch_sim.py"
    code = code.replace("def main(", helper_fn + "def main(", 1)

code, n_lp = re.subn(
    r"mujoco\.viewer\.launch_passive\([^)]*\)",
    "_launch_mujoco_viewer(model, data)",
    code,
)

ast.parse(code)
sim_path.write_text(code)

m = mujoco.MjModel.from_xml_path("world_catch.xml")
print(f"[OK] Enabled native MuJoCo UI panels across {n_lp} viewer launch call(s) & verified world_catch.xml.")
