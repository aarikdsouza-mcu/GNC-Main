import ast
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco

F_MAX = 520.0
F_MIN = 156.0
ISP = 214.0
G0 = 9.80665
VE = ISP * G0
M_DOT_MAX = F_MAX / VE
M_PROP_RES = 0.80
LOW_THRUST_GATE = 0.80 * F_MAX  # 416.0 N


def patch_python_file(path: Path) -> int:
    if not path.exists():
        return 0
    src = path.read_text()
    shutil.copy2(path, f"{path}.bak_520n")
    edits = 0

    # 1. Update top-level and class propulsion constants
    const_rules = [
        (r"^([ \t]*(?:T_MAX_N|T_MAX|F_MAX|MAX_THRUST)\s*=\s*)[0-9.]+", rf"\g<1>{F_MAX:.1f}"),
        (r"^([ \t]*(?:T_MIN_N|T_MIN|F_MIN|MIN_THRUST)\s*=\s*)[0-9.]+", rf"\g<1>{F_MIN:.1f}"),
        (r"^([ \t]*(?:MIN_THROTTLE|THROTTLE_MIN)\s*=\s*)[0-9.]+", r"\g<1>0.30"),
        (r"^([ \t]*(?:ISP_SEC|ISP|I_SP|isp)\s*=\s*)[0-9.]+", rf"\g<1>{ISP:.1f}"),
        (r"^([ \t]*(?:VE_EXHAUST|VE|V_E|v_e)\s*=\s*)[0-9.]+", rf"\g<1>{VE:.4f}"),
        (r"^([ \t]*(?:MDOT_MAX|M_DOT_MAX|mdot_max)\s*=\s*)[^\n#]+", rf"\g<1>{M_DOT_MAX:.6f}  "),
        (r"^([ \t]*(?:M_PROP_RESERVE|PROP_RESERVE|m_prop_reserve)\s*=\s*)[0-9.]+", rf"\g<1>{M_PROP_RES:.2f}"),
    ]
    for pat, rep in const_rules:
        src, n = re.subn(pat, rep, src, flags=re.M)
        edits += n

    # 2. Update hardcoded 420.0 / 168.0 / 336.0 propulsion literals inside solver, engine & abort gates
    literal_rules = [
        (r"\b420\.0\b", f"{F_MAX:.1f}"),
        (r"\b168\.0\b", f"{F_MIN:.1f}"),
        (r"\b336\.0\b", f"{LOW_THRUST_GATE:.1f}"),
        (r"\b209\.93\b", f"{ISP:.1f}"),
        (r"\b2058\.71\b", f"{VE:.4f}"),
        (r"\b0\.204011\b", f"{M_DOT_MAX:.6f}"),
    ]
    for pat, rep in literal_rules:
        src, n = re.subn(pat, rep, src)
        edits += n

    # 3. Ensure propellant mass depletion enforces m_dot = F_cmd / (ISP * G0) and max(0.80, ...)
    src, n_mdot = re.subn(
        r"^([ \t]*(?:self\.)?m_dot\s*=\s*)[^\n]+$",
        r"\g<1>thrust_cmd / (214.0 * 9.80665)" if "thrust_cmd" in src else r"\g<1>F_cmd / (214.0 * 9.80665)",
        src,
        flags=re.M,
    )
    edits += n_mdot

    src, n_mprop = re.subn(
        r"^([ \t]*)(self\.m_prop|m_prop)\s*=\s*max\(\s*[0-9.]+\s*,\s*\2\s*-\s*(?:self\.)?m_dot\s*\*\s*dt\s*\)",
        r"\1\2 = max(0.80, \2 - m_dot * dt)" if "self.m_dot" not in src else r"\1\2 = max(0.80, \2 - self.m_dot * dt)",
        src,
        flags=re.M,
    )
    edits += n_mprop

    ast.parse(src)
    path.write_text(src)
    return edits


py_edits = 0
for fname in ("ship_gnc.py", "gnc_catch_sim.py"):
    n = patch_python_file(Path(fname))
    py_edits += n
    print(f"[OK] Patched {fname} ({n} updates, AST verified)")

# 4. Update MuJoCo main thrust actuator ctrlrange to accommodate 520.0 N
xml_edits = 0
for xp in sorted(Path(".").glob("*.xml")):
    tree = ET.parse(xp)
    root = tree.getroot()
    changed = False
    for act in root.findall(".//actuator/*"):
        aname = act.get("name", "").lower()
        crange = act.get("ctrlrange", "")
        if any(k in aname for k in ("thrust", "main", "raptor", "engine")) and crange:
            parts = [float(x) for x in crange.split()]
            if len(parts) == 2 and parts[1] >= 350.0:
                act.set("ctrlrange", f"{parts[0]:.1f} {F_MAX:.1f}")
                changed = True
                xml_edits += 1
                print(f"[OK] {xp.name}: updated actuator '{act.get('name')}' ctrlrange -> '{parts[0]:.1f} {F_MAX:.1f}'")
    if changed:
        shutil.copy2(xp, f"{xp}.bak_520n")
        ET.indent(tree, space="  ")
        tree.write(xp, encoding="unicode")

# 5. Verify clean MuJoCo model compilation
world_xml = "world_catch.xml" if Path("world_catch.xml").exists() else "ship_starship.xml"
m = mujoco.MjModel.from_xml_path(world_xml)
print(f"[OK] Compiled {world_xml} cleanly (nu={m.nu}, {py_edits} Python edits, {xml_edits} XML edits).")
