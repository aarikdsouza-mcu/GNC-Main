import math
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np

xp = Path("ship_starship.xml")
tree = ET.parse(xp)
root = tree.getroot()

print("--- Inspecting ship_starship.xml bodies & actuators ---")
for b in root.findall(".//body"):
    iner = b.find("inertial")
    print(f"Body '{b.get('name')}': pos={b.get('pos')} | inertial={iner.attrib if iner is not None else None}")
    for j in b.findall("joint"):
        print(f"  Joint '{j.get('name')}': type={j.get('type')} axis={j.get('axis')} range={j.get('range')} damping={j.get('damping')}")

act_block = root.find(".//actuator")
if act_block is not None:
    for a in act_block:
        print(f"Actuator '{a.get('name')}' ({a.tag}): {a.attrib}")

# Ensure TVC gimbal & flap child bodies have physical rotational inertia & matched damping for dt=0.002s
for b in root.findall(".//body"):
    bname = b.get("name", "")
    iner = b.find("inertial")
    if ("tvc" in bname or "gimbal" in bname) and iner is not None:
        # Outer gimbal ring vs inner engine nozzle
        if "ring" in bname:
            iner.set("mass", "0.15")
            iner.set("diaginertia", "0.0012 0.0012 0.0018")
        else:
            iner.set("mass", "1.25")
            iner.set("diaginertia", "0.0180 0.0180 0.0085")
        for j in b.findall("joint"):
            j.set("damping", "0.35")
            j.set("armature", "0.005")
    elif "flap_aft" in bname:
        for j in b.findall("joint"):
            j.set("damping", "0.45")
            j.set("armature", "0.004")
    elif "flap_fwd" in bname:
        for j in b.findall("joint"):
            j.set("damping", "0.30")
            j.set("armature", "0.003")

if act_block is not None:
    for a in act_block:
        aname = a.get("name", "")
        if "tvc" in aname:
            # Critically damped position servo for 1.40 kg TVC assembly at dt = 0.002 s
            a.set("kp", "45.0")
            if a.tag == "position":
                a.set("kv", "1.8")
            a.set("forcerange", "-25 25")
        elif "flap_aft" in aname:
            a.set("kp", "65.0")
            if a.tag == "position":
                a.set("kv", "2.4")
            a.set("forcerange", "-15 15")
        elif "flap_fwd" in aname:
            a.set("kp", "45.0")
            if a.tag == "position":
                a.set("kv", "1.6")
            a.set("forcerange", "-10 10")

ET.indent(tree, space="  ")
tree.write(xp, encoding="unicode")

# Test step-by-step physics stability before running full GNC loop
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

for step in range(5):
    mujoco.mj_step(m, d)
    if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)) and np.all(np.isfinite(d.qacc))):
        bad_acc = np.where(~np.isfinite(d.qacc))[0]
        raise RuntimeError(f"Instability at step {step} (t={d.time:.4f}s), non-finite qacc indices: {bad_acc}")

print(f"[OK] Physics verified stable across 5 steps (t={d.time:.4f}s, max |qacc|={np.max(np.abs(d.qacc)):.2f}).")
