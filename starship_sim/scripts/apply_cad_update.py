import ast
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

# 1. Backup existing files
for fname in ("ship_starship.xml", "starship_1_20.xml", "ship_gnc.py", "gnc_catch_sim.py"):
    src = Path(fname)
    if src.exists():
        shutil.copy2(src, f"{fname}.bak_cad2")

# 2. Repair & update gnc_catch_sim.py
sim_path = Path("gnc_catch_sim.py")
sim_code = sim_path.read_text()

# Fix corrupted multiline import block from tower_controller if still present
sim_code = re.sub(
    r"(?s)from tower_controller import \(.*?MechazillaTowerController,\s*\)",
    (
        "from tower_controller import (\n"
        "    ARM_CLOSE_ANGLE,\n"
        "    CORRIDOR_RADIUS,\n"
        "    DIVERT_PAD_RADIUS,\n"
        "    DIVERT_PAD_XY,\n"
        "    HOVER_TARGET,\n"
        "    MechazillaTowerController,\n"
        ")"
    ),
    sim_code,
    count=1,
)

# Restore indented _DROP_ALTITUDE_M lines stripped inside _on_viewer_key and main()
sim_code = re.sub(
    r'(elif keycode in \(ord\("-"\), ord\("_"\), ord\("\["\), 333\):\s*\n)(?:\s*_DROP_ALTITUDE_M\s*=.*\n)?(\s*DROP_ALTITUDE = _DROP_ALTITUDE_M)',
    r'\1        _DROP_ALTITUDE_M = max(80.0, _DROP_ALTITUDE_M - 25.0)\n\2',
    sim_code,
)
sim_code = re.sub(
    r'(if args\.altitude is not None:\s*\n)(?:\s*_DROP_ALTITUDE_M\s*=.*\n)?(\s*DROP_ALTITUDE = _DROP_ALTITUDE_M)',
    r'\1        _DROP_ALTITUDE_M = max(80.0, float(args.altitude))\n\2',
    sim_code,
)
sim_code = re.sub(
    r'(def _init_mc_worker\([^\n]+\):\s*\n\s*global [^\n]+\n)(?:\s*_DROP_ALTITUDE_M\s*=.*\n)?(\s*DROP_ALTITUDE = drop_alt)',
    r'\1    _DROP_ALTITUDE_M = drop_alt\n\2',
    sim_code,
)

# Remove ONLY unindented (column-0) constant definitions to avoid touching local variables
vars_to_clean = [
    "M_DRY", "M_PROP_LANDING", "M_DESCENT_START", "M_LIFTOFF", "M_CATCH_MIN",
    "_DROP_ALTITUDE_M", "HULL_DIAMETER", "DRAG_AREA", "M_PROP_N2O", "M_PROP_ETH",
    "M_PROP_TOTAL", "M_PROP_ASCENT", "T_ASCENT_BURN", "M_PROP_USABLE", "M_PROP_RESERVE",
    "T_MAX_N", "MDOT_MAX", "VE_EXHAUST", "ISP_SEC", "IXX_TARGET", "IZZ_TARGET",
]
for v in vars_to_clean:
    sim_code = re.sub(rf"^{v}\s*=.*$\n?", "", sim_code, flags=re.M)

sim_code = re.sub(r"^# === (?:Mission Mass|675\.0 m Apogee|Finalized 0\.350 m CAD).*$\n?", "", sim_code, flags=re.M)
sim_code = re.sub(r"^DEFAULT_DROP_ALTITUDE_M\s*=\s*[0-9.]+", "DEFAULT_DROP_ALTITUDE_M = 1592.9", sim_code, flags=re.M)

constants_block = (
    "\n# === Finalized 0.350 m CAD Mission Mass & Trajectory Constants ===\n"
    "M_DRY = 22.50                 # kg (total dry vehicle mass)\n"
    "M_PROP_LANDING = 6.80         # kg (6.00 kg usable + 0.80 kg hard catch reserve)\n"
    "M_DESCENT_START = 29.30       # kg (25.20 kg core + 4.10 kg flaps/engine at 1592.9 m)\n"
    "M_LIFTOFF = 36.00             # kg (31.90 kg core + 4.10 kg flaps/engine; 13.50 kg total prop)\n"
    "M_CATCH_MIN = 23.30           # kg (19.20 kg catch core + 4.10 kg flaps/engine)\n"
    "_DROP_ALTITUDE_M = 1592.9     # m (apogee drop altitude)\n"
    "HULL_DIAMETER = 0.350         # m (350.0 mm outer hull diameter)\n"
    "DRAG_AREA = 0.0962            # m^2 (pi * 0.175^2 frontal area)\n"
)

anchor = "    MechazillaTowerController,\n)"
assert anchor in sim_code, "Could not locate tower_controller import anchor in gnc_catch_sim.py"
sim_code = sim_code.replace(anchor, anchor + "\n" + constants_block, 1)
sim_code = re.sub(r"\n{3,}", "\n\n", sim_code)

ast.parse(sim_code)
sim_path.write_text(sim_code)
print("[OK] gnc_catch_sim.py syntax repaired and CAD constants applied.")

# 3. Synchronize ship_gnc.py with 0.350 m CAD specs (420 N, +-15 deg TVC, 6.80 kg landing prop, 8x6 N RCS)
gnc_path = Path("ship_gnc.py")
pin_offset_z = 0.811
if gnc_path.exists():
    gnc_code = gnc_path.read_text()
    gnc_code = re.sub(r"TVC_MAX_RAD\s*=\s*[^\n]+", "TVC_MAX_RAD = 0.2618  # +-15.0 deg linear TVC", gnc_code)
    gnc_code = re.sub(r"M_PROP_INIT\s*=\s*[0-9.]+", "M_PROP_INIT = 6.80", gnc_code)
    gnc_code = re.sub(r"thrust_max\s*:\s*float\s*=\s*[0-9.]+", "thrust_max: float = 420.0", gnc_code)
    gnc_code = re.sub(r"self\.thrust_max\s*=\s*[0-9.]+", "self.thrust_max = 420.0", gnc_code)
    gnc_code = re.sub(r"self\.m_prop\s*=\s*[0-9.]+", "self.m_prop = 6.80", gnc_code)
    m_pin = re.search(r"PIN_OFFSET_Z\s*=\s*([0-9.]+)", gnc_code)
    if m_pin:
        pin_offset_z = float(m_pin.group(1))

    # Update apply_dual_rcs to support the finalized 8 x 6.0 N cold-gas RCS layout
    rcs_override = '''

_CAD8_RCS_CACHE = {"init": False, "ids": {}}


def _apply_cad8_rcs(model, data, phase: str, q_nav, q_des, omega_nav) -> bool:
    if not _CAD8_RCS_CACHE["init"]:
        names = [
            "rcs_nose_px_act", "rcs_nose_nx_act",
            "rcs_nose_py_act", "rcs_nose_ny_act",
            "rcs_aft_roll_px_py_act", "rcs_aft_roll_px_ny_act",
            "rcs_aft_roll_nx_py_act", "rcs_aft_roll_nx_ny_act",
        ]
        _CAD8_RCS_CACHE["ids"] = {
            n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names
        }
        _CAD8_RCS_CACHE["init"] = True

    ids = _CAD8_RCS_CACHE["ids"]
    if ids.get("rcs_nose_px_act", -1) < 0:
        return False

    for aid in ids.values():
        if aid >= 0:
            data.ctrl[aid] = 0.0

    if phase == "CAUGHT":
        return True

    q_err = quat_mul(quat_conj(q_nav), q_des)
    sign_w = 1.0 if q_err[0] >= 0.0 else -1.0
    e_att = -2.0 * sign_w * q_err[1:4]
    u_cmd = np.clip(14.0 * e_att - 6.5 * omega_nav, -6.0, 6.0)

    # Pitch (tau_y): nose_nx pitches +Y, nose_px pitches -Y
    if u_cmd[1] > 0.05:
        data.ctrl[ids["rcs_nose_nx_act"]] = float(u_cmd[1])
    elif u_cmd[1] < -0.05:
        data.ctrl[ids["rcs_nose_px_act"]] = float(-u_cmd[1])

    # Roll/Lateral attitude (tau_x): nose_py generates +X torque, nose_ny generates -X torque
    if u_cmd[0] > 0.05:
        data.ctrl[ids["rcs_nose_py_act"]] = float(u_cmd[0])
    elif u_cmd[0] < -0.05:
        data.ctrl[ids["rcs_nose_ny_act"]] = float(-u_cmd[0])

    # Z-axis roll (tau_z): coupled aft roll pairs
    if u_cmd[2] > 0.05:
        val = float(min(6.0, 0.5 * u_cmd[2]))
        data.ctrl[ids["rcs_aft_roll_px_py_act"]] = val
        data.ctrl[ids["rcs_aft_roll_nx_ny_act"]] = val
    elif u_cmd[2] < -0.05:
        val = float(min(6.0, -0.5 * u_cmd[2]))
        data.ctrl[ids["rcs_aft_roll_px_ny_act"]] = val
        data.ctrl[ids["rcs_aft_roll_nx_py_act"]] = val

    return True
'''
    if "_apply_cad8_rcs" not in gnc_code and "def apply_dual_rcs(" in gnc_code:
        gnc_code = gnc_code.replace(
            "def apply_dual_rcs(",
            rcs_override + "\n\ndef apply_dual_rcs(",
            1,
        )
        gnc_code = re.sub(
            r"(def apply_dual_rcs\([^\n]+\):\s*\n)",
            r"\1    if _apply_cad8_rcs(model, data, phase, q_nav, q_des, omega_nav):\n        return\n",
            gnc_code,
            count=1,
        )

    ast.parse(gnc_code)
    gnc_path.write_text(gnc_code)
    print("[OK] ship_gnc.py updated (420 N, +-15 deg TVC, 6.80 kg prop, 8x6 N RCS).")

# 4. Update ship_starship.xml (and starship_1_20.xml if present)
rcs_specs = [
    ("rcs_nose_px", "0.175 0 1.68", "0.7071 0 0.7071 0"),
    ("rcs_nose_nx", "-0.175 0 1.68", "0.7071 0 -0.7071 0"),
    ("rcs_nose_py", "0 0.175 1.68", "0.7071 -0.7071 0 0"),
    ("rcs_nose_ny", "0 -0.175 1.68", "0.7071 0.7071 0 0"),
    ("rcs_aft_roll_px_py", "0.175 0 0.35", "0.7071 0.7071 0 0"),
    ("rcs_aft_roll_px_ny", "0.175 0 0.35", "0.7071 -0.7071 0 0"),
    ("rcs_aft_roll_nx_py", "-0.175 0 0.35", "0.7071 0.7071 0 0"),
    ("rcs_aft_roll_nx_ny", "-0.175 0 0.35", "0.7071 -0.7071 0 0"),
]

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

    if ship_body is not None:
        inertial = ship_body.find("inertial")
        if inertial is not None:
            inertial.set("pos", "0 0 0.909")
            inertial.set("mass", "25.20")
            inertial.set("diaginertia", "5.572 5.572 0.317")

        for g in ship_body.findall("geom"):
            gname = g.get("name", "")
            gtype = g.get("type", "sphere")
            vals = [float(x) for x in g.get("size", "0.175").split()]
            if "hull_main" in gname or "fuselage" in gname:
                if g.get("fromto"):
                    g.set("size", "0.175")
                    g.set("fromto", "0 0 0.00 0 0 1.44")
                elif len(vals) >= 2:
                    g.set("size", f"0.175 {vals[1]}")
                else:
                    g.set("size", "0.175")
            elif "hull_nose" in gname or "nose" in gname:
                if g.get("fromto"):
                    g.set("size", "0.175")
                    g.set("fromto", "0 0 1.44 0 0 1.94")
                elif gtype == "ellipsoid":
                    z_rad = vals[2] if len(vals) >= 3 and vals[2] > 0 else 0.50
                    g.set("size", f"0.175 0.175 {z_rad}")
                    pos_vals = [float(x) for x in g.get("pos", "0 0 1.44").split()]
                    if len(pos_vals) == 3 and pos_vals[2] + z_rad > 2.05:
                        g.set("pos", f"{pos_vals[0]} {pos_vals[1]} {1.94 - z_rad:.4f}")
                elif gtype in ("cylinder", "capsule"):
                    h_len = vals[1] if len(vals) >= 2 and vals[1] > 0 else 0.25
                    g.set("size", f"0.175 {h_len}")
                else:
                    g.set("size", "0.175")

        for s in ship_body.findall("site"):
            if s.get("name") == "pin_center_site":
                s.set("pos", f"0 0 {0.909 + pin_offset_z:.4f}")

        for sub in ship_body.findall(".//body"):
            bname = sub.get("name", "")
            sub_in = sub.find("inertial")
            sub_g = sub.find("geom")
            if "flap_aft" in bname:
                sign = "-0.175" if ("right" in bname or "-" in sub.get("pos", "")) else "0.175"
                sub.set("pos", f"0 {sign} 0.25")
                if sub_in is not None:
                    sub_in.set("mass", "0.85")
                    sub_in.set("diaginertia", "0.0122 0.0095 0.0029")
                if sub_g is not None:
                    sub_g.set("size", "0.175 0.095 0.015")
            elif "flap_fwd" in bname:
                sign = "-0.145" if ("right" in bname or "-" in sub.get("pos", "")) else "0.145"
                sub.set("pos", f"0 {sign} 1.62")
                if sub_in is not None:
                    sub_in.set("mass", "0.50")
                    sub_in.set("diaginertia", "0.0042 0.0033 0.0010")
                if sub_g is not None:
                    sub_g.set("size", "0.135 0.075 0.015")
            elif "tvc" in bname or "gimbal" in bname:
                sub.set("pos", "0 0 0.155")
                if sub_in is not None:
                    sub_in.set("mass", "1.40")
                for j in sub.findall(".//joint"):
                    if j.get("range"):
                        j.set("range", "-0.2618 0.2618")

        for s in list(ship_body.findall("site")):
            if "rcs" in s.get("name", ""):
                ship_body.remove(s)

        for sname, spos, squat in rcs_specs:
            ET.SubElement(ship_body, "site", name=sname, pos=spos, quat=squat, size="0.015", rgba="0.2 0.8 1 0.9")

    act_block = root.find(".//actuator")
    if act_block is not None:
        for act in list(act_block):
            aname = act.get("name", "")
            if "thrust" in aname or "main" in aname:
                act.set("ctrlrange", "0 420")
            elif "flap_aft" in aname:
                act.set("kp", "95")
                if "kv" in act.attrib:
                    act.set("kv", "6.5")
                act.set("forcerange", "-15 15")
            elif "tvc" in aname:
                act.set("ctrlrange", "-0.2618 0.2618")
            elif "rcs" in aname:
                act_block.remove(act)

        for sname, _, _ in rcs_specs:
            ET.SubElement(
                act_block,
                "general",
                name=f"{sname}_act",
                site=sname,
                gear="0 0 -1 0 0 0",
                ctrllimited="true",
                ctrlrange="0 6.0",
            )

    ET.indent(tree, space="  ")
    tree.write(xp, encoding="unicode")
    print(f"[OK] {xp} updated with finalized 0.350 m CAD parameters.")

# 5. Verify MuJoCo model compilation
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
print(f"[OK] MuJoCo compiled {world_xml} cleanly (nq={m.nq}, nv={m.nv}, nu={m.nu}).")
