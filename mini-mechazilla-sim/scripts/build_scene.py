from pathlib import Path
import numpy as np


def look_at_xyaxes(eye: list[float], target: list[float], up: list[float]) -> str:
    """Computes MuJoCo camera xyaxes='x1 x2 x3 y1 y2 y3' from eye, target, and up vectors."""
    e = np.asarray(eye, dtype=float)
    t = np.asarray(target, dtype=float)
    u = np.asarray(up, dtype=float)

    forward = t - e
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, u)
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    cam_up /= np.linalg.norm(cam_up)
    return (
        f"{right[0]:.5f} {right[1]:.5f} {right[2]:.5f} "
        f"{cam_up[0]:.5f} {cam_up[1]:.5f} {cam_up[2]:.5f}"
    )


def rot2d(vec: np.ndarray, deg: float) -> np.ndarray:
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]], dtype=float)


def build_tower_xml() -> str:
    """Builds the 6-bay lattice catch tower in catch_tower-local coordinates."""
    lines: list[str] = []
    x0, x1 = -0.22, 0.26
    y0, y1 = -0.22, 0.22
    n_bays = 6
    bay_h = 0.80
    z_base = 0.20
    z_top = z_base + n_bays * bay_h  # 5.00 m

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for b in range(n_bays):
        zb0 = z_base + b * bay_h
        zb1 = zb0 + bay_h
        z_mid = 0.5 * (zb0 + zb1)
        half_h = 0.5 * bay_h

        for idx, (cx, cy) in enumerate(corners):
            lines.append(
                f'      <geom name="tower_col_{b}_{idx}" type="box" pos="{cx} {cy} {z_mid:.3f}" '
                f'size="0.025 0.025 {half_h:.3f}" material="tower_gunmetal" contype="0" conaffinity="0"/>'
            )

        zb = zb1
        lines.append(f'      <geom name="girt_f_{b}" type="capsule" fromto="{x1} {y0} {zb:.3f} {x1} {y1} {zb:.3f}" size="0.014" material="tower_gunmetal" contype="0" conaffinity="0"/>')
        lines.append(f'      <geom name="girt_b_{b}" type="capsule" fromto="{x0} {y0} {zb:.3f} {x0} {y1} {zb:.3f}" size="0.014" material="tower_gunmetal" contype="0" conaffinity="0"/>')
        lines.append(f'      <geom name="girt_l_{b}" type="capsule" fromto="{x0} {y1} {zb:.3f} {x1} {y1} {zb:.3f}" size="0.014" material="tower_gunmetal" contype="0" conaffinity="0"/>')
        lines.append(f'      <geom name="girt_r_{b}" type="capsule" fromto="{x0} {y0} {zb:.3f} {x1} {y0} {zb:.3f}" size="0.014" material="tower_gunmetal" contype="0" conaffinity="0"/>')

        faces = [
            ((x1, y0), (x1, y1)),
            ((x0, y0), (x0, y1)),
            ((x0, y1), (x1, y1)),
            ((x0, y0), (x1, y0)),
        ]
        for f_idx, ((ax, ay), (bx, by)) in enumerate(faces):
            lines.append(
                f'      <geom name="diag_a_{b}_{f_idx}" type="capsule" '
                f'fromto="{ax} {ay} {zb0:.3f} {bx} {by} {zb1:.3f}" size="0.010" '
                f'material="galv_steel" contype="0" conaffinity="0"/>'
            )
            lines.append(
                f'      <geom name="diag_b_{b}_{f_idx}" type="capsule" '
                f'fromto="{bx} {by} {zb0:.3f} {ax} {ay} {zb1:.3f}" size="0.010" '
                f'material="galv_steel" contype="0" conaffinity="0"/>'
            )

    lines.append(
        f'      <geom name="crown_cap" type="box" pos="0.02 0 {z_top + 0.03:.3f}" '
        f'size="0.26 0.26 0.03" material="tower_gunmetal" contype="0" conaffinity="0"/>'
    )
    return "\n".join(lines)


def build_arm_truss_xml(side: str, lat_sign: float, rot_deg: float) -> str:
    def rpt(xc: float, yc: float) -> tuple[float, float]:
        p = rot2d(np.array([xc, yc]), rot_deg)
        return float(p[0]), float(p[1])

    y_in = -lat_sign * 0.075
    yo0 = lat_sign * 0.095
    yo1 = -lat_sign * 0.025
    xs = [0.05, 0.25, 0.45, 0.65, 0.84]

    def yo_at(x: float) -> float:
        u = (x - 0.05) / 0.79
        return yo0 * (1.0 - u) + yo1 * u

    p_in0 = rpt(0.03, y_in)
    p_in1 = rpt(0.85, y_in)
    p_out0 = rpt(0.05, yo0)
    p_out1 = rpt(0.84, yo1)
    p_bmp = rpt(0.44, -lat_sign * 0.059)
    p_hb0 = rpt(-0.02, lat_sign * 0.14)
    p_hb1 = rpt(0.22, lat_sign * 0.08)
    p_hr1 = rpt(0.45, lat_sign * 0.03)
    pad_ang = np.deg2rad(rot_deg)

    lines = [
        f'        <geom name="{side}_chord_in_top" type="capsule" fromto="{p_in0[0]:.4f} {p_in0[1]:.4f} 0.068 {p_in1[0]:.4f} {p_in1[1]:.4f} 0.068" size="0.012" material="mat_signal_red" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_chord_in_bot" type="capsule" fromto="{p_in0[0]:.4f} {p_in0[1]:.4f} -0.068 {p_in1[0]:.4f} {p_in1[1]:.4f} -0.068" size="0.012" material="mat_signal_red" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_chord_out_top" type="capsule" fromto="{p_out0[0]:.4f} {p_out0[1]:.4f} 0.056 {p_out1[0]:.4f} {p_out1[1]:.4f} 0.042" size="0.010" material="mat_signal_red" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_chord_out_bot" type="capsule" fromto="{p_out0[0]:.4f} {p_out0[1]:.4f} -0.056 {p_out1[0]:.4f} {p_out1[1]:.4f} -0.042" size="0.010" material="mat_signal_red" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_tip_cap" type="capsule" fromto="{p_in1[0]:.4f} {p_in1[1]:.4f} -0.068 {p_in1[0]:.4f} {p_in1[1]:.4f} 0.068" size="0.013" material="tower_gunmetal" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_clevis_top" type="cylinder" pos="0.0 0.0 0.068" size="0.028 0.016" material="tower_gunmetal" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_clevis_bot" type="cylinder" pos="0.0 0.0 -0.068" size="0.028 0.016" material="tower_gunmetal" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_catch_bumper" type="box" pos="{p_bmp[0]:.4f} {p_bmp[1]:.4f} 0.075" euler="0 0 {pad_ang:.5f}" size="0.39 0.015 0.006" material="mat_hazard" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_hyd_barrel" type="capsule" fromto="{p_hb0[0]:.4f} {p_hb0[1]:.4f} -0.015 {p_hb1[0]:.4f} {p_hb1[1]:.4f} -0.015" size="0.019" material="tower_gunmetal" contype="0" conaffinity="0"/>',
        f'        <geom name="{side}_hyd_rod" type="capsule" fromto="{p_hb1[0]:.4f} {p_hb1[1]:.4f} -0.015 {p_hr1[0]:.4f} {p_hr1[1]:.4f} -0.015" size="0.010" material="booster_steel" contype="0" conaffinity="0"/>',
    ]

    for i, x in enumerate(xs):
        yo = yo_at(x)
        zt = 0.056 * (1.0 - i / 4.0) + 0.042 * (i / 4.0)
        pi = rpt(x, y_in)
        po = rpt(x, yo)
        lines.extend([
            f'        <geom name="{side}_rib_in_{i}" type="capsule" fromto="{pi[0]:.4f} {pi[1]:.4f} -0.068 {pi[0]:.4f} {pi[1]:.4f} 0.068" size="0.008" material="tower_gunmetal" contype="0" conaffinity="0"/>',
            f'        <geom name="{side}_rib_out_{i}" type="capsule" fromto="{po[0]:.4f} {po[1]:.4f} -{zt:.3f} {po[0]:.4f} {po[1]:.4f} {zt:.3f}" size="0.007" material="tower_gunmetal" contype="0" conaffinity="0"/>',
            f'        <geom name="{side}_tie_top_{i}" type="capsule" fromto="{pi[0]:.4f} {pi[1]:.4f} 0.068 {po[0]:.4f} {po[1]:.4f} {zt:.3f}" size="0.007" material="mat_signal_red" contype="0" conaffinity="0"/>',
            f'        <geom name="{side}_tie_bot_{i}" type="capsule" fromto="{pi[0]:.4f} {pi[1]:.4f} -0.068 {po[0]:.4f} {po[1]:.4f} -{zt:.3f}" size="0.007" material="mat_signal_red" contype="0" conaffinity="0"/>',
        ])

    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        yo_a, yo_b = yo_at(x0), yo_at(x1)
        zt_a = 0.056 * (1.0 - i / 4.0) + 0.042 * (i / 4.0)
        zt_b = 0.056 * (1.0 - (i + 1) / 4.0) + 0.042 * ((i + 1) / 4.0)
        pi0, pi1 = rpt(x0, y_in), rpt(x1, y_in)
        po0, po1 = rpt(x0, yo_a), rpt(x1, yo_b)
        zi0, zi1 = (-0.068, 0.068) if i % 2 == 0 else (0.068, -0.068)
        zo0, zo1 = (-zt_a, zt_b) if i % 2 == 0 else (zt_a, -zt_b)
        lines.extend([
            f'        <geom name="{side}_diag_in_{i}" type="capsule" fromto="{pi0[0]:.4f} {pi0[1]:.4f} {zi0:.3f} {pi1[0]:.4f} {pi1[1]:.4f} {zi1:.3f}" size="0.007" material="tower_gunmetal" contype="0" conaffinity="0"/>',
            f'        <geom name="{side}_diag_out_{i}" type="capsule" fromto="{po0[0]:.4f} {po0[1]:.4f} {zo0:.3f} {po1[0]:.4f} {po1[1]:.4f} {zo1:.3f}" size="0.006" material="tower_gunmetal" contype="0" conaffinity="0"/>',
            f'        <geom name="{side}_diag_plan_t_{i}" type="capsule" fromto="{pi0[0]:.4f} {pi0[1]:.4f} 0.068 {po1[0]:.4f} {po1[1]:.4f} {zt_b:.3f}" size="0.006" material="tower_gunmetal" contype="0" conaffinity="0"/>',
            f'        <geom name="{side}_diag_plan_b_{i}" type="capsule" fromto="{pi0[0]:.4f} {pi0[1]:.4f} -0.068 {po1[0]:.4f} {po1[1]:.4f} -{zt_b:.3f}" size="0.006" material="tower_gunmetal" contype="0" conaffinity="0"/>',
        ])

    return "\n".join(lines)


def build_arm_xml(side: str, lat_sign: float, x_piv: float, y_piv: float, z_arm: float, q_close_rad: float = 0.44) -> str:
    open_deg = float(np.rad2deg(q_close_rad))
    piv_c = np.array([x_piv, lat_sign * y_piv])
    rot_deg = lat_sign * open_deg

    # Closed pad sits at |y| in [0.161, 0.201] m with top surface at z = 4.072 m
    # (catches the 0.225 m capture_collar with 64 mm overlap per side)
    pad_c = np.array([1.15, lat_sign * 0.181]) - piv_c
    pad_o = rot2d(pad_c, rot_deg)
    pad_ang = float(np.deg2rad(rot_deg))

    beam_in_c = np.array([0.80, lat_sign * 0.215]) - piv_c
    beam_in_o = rot2d(beam_in_c, rot_deg)

    root_c = np.array([0.22, lat_sign * 0.110]) - piv_c
    root_o = rot2d(root_c, rot_deg)
    root_ang = float(np.deg2rad(rot_deg + lat_sign * 22.0))

    axis_str = "0 0 -1" if lat_sign > 0 else "0 0 1"
    return f"""      <body name="arm_{side}" pos="{x_piv:.4f} {lat_sign * y_piv:.4f} {z_arm:.4f}">
        <inertial pos="{beam_in_o[0]:.4f} {beam_in_o[1]:.4f} 0" mass="3.8" diaginertia="0.45 0.45 0.45"/>
        <joint name="hinge_{side}" type="hinge" pos="0 0 0" axis="{axis_str}" range="0 0.48" armature="0.35" damping="135"/>
        <geom name="arm_root_{side}" type="box" pos="{root_o[0]:.4f} {root_o[1]:.4f} 0" euler="0 0 {root_ang:.5f}" size="0.24 0.028 0.065" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom name="arm_beam_{side}" type="box" pos="{beam_in_o[0]:.4f} {beam_in_o[1]:.4f} 0" euler="0 0 {pad_ang:.5f}" size="0.42 0.010 0.018" material="mat_signal_red" contype="0" conaffinity="0"/>
{build_arm_truss_xml(side, lat_sign, rot_deg)}
        <geom name="pad_{side}" type="box" pos="{pad_o[0]:.4f} {pad_o[1]:.4f} 0.0300" euler="0 0 {pad_ang:.5f}" size="0.34 0.020 0.042" material="titanium_nozzle" friction="1.2 0.02 0.01" solref="0.015 1.0"/>
      </body>"""


def build_booster_xml() -> str:
    fin_specs = [
        ("px", (0.155, 0.0, 0.33), (1, 0, 0), (0.072, 0.0, 0.0), 1.0, 0.0),
        ("nx", (-0.155, 0.0, 0.33), (1, 0, 0), (-0.072, 0.0, 0.0), -1.0, 0.0),
        ("py", (0.0, 0.155, 0.33), (0, 1, 0), (0.0, 0.072, 0.0), 0.0, 1.0),
        ("ny", (0.0, -0.155, 0.33), (0, 1, 0), (0.0, -0.072, 0.0), 0.0, -1.0),
    ]

    # Open-cell diagonal waffle vanes inside r in [0.024, 0.120], lat in [-0.046, +0.046]
    diag_local = [
        (0.026, -0.046, 0.118,  0.046),
        (0.024, -0.015, 0.085,  0.046),
        (0.057, -0.046, 0.120,  0.015),
        (0.026,  0.046, 0.118, -0.046),
        (0.057,  0.046, 0.120, -0.015),
        (0.024,  0.015, 0.085, -0.046),
    ]

    def map_fin_pt(r: float, lat: float, sx: float, sy: float) -> tuple[float, float]:
        if sx != 0.0:
            return sx * r, lat
        return lat, sy * r

    def box_between(name: str, p0: tuple[float, float], p1: tuple[float, float], half_thick: float, half_h: float, mat: str) -> str:
        mx = 0.5 * (p0[0] + p1[0])
        my = 0.5 * (p0[1] + p1[1])
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        half_len = 0.5 * float(np.hypot(dx, dy))
        ang = float(np.arctan2(dy, dx))
        return (
            f'        <geom name="{name}" type="box" pos="{mx:.4f} {my:.4f} 0" '
            f'euler="0 0 {ang:.5f}" size="{half_len:.4f} {half_thick:.4f} {half_h:.4f}" '
            f'material="{mat}" contype="0" conaffinity="0"/>'
        )

    fin_lines: list[str] = []
    for tag, bpos, axis, ipos, sx, sy in fin_specs:
        p_hub0 = map_fin_pt(-0.006, 0.0, sx, sy)
        p_hub1 = map_fin_pt(0.024, 0.0, sx, sy)
        p_in_l = map_fin_pt(0.024, -0.046, sx, sy)
        p_in_r = map_fin_pt(0.024, 0.046, sx, sy)
        p_out_l = map_fin_pt(0.122, -0.054, sx, sy)
        p_out_r = map_fin_pt(0.122, 0.054, sx, sy)

        fin_lines.extend([
            f'      <body name="fin_{tag}" pos="{bpos[0]:.3f} {bpos[1]:.3f} {bpos[2]:.3f}">',
            f'        <inertial pos="{ipos[0]:.3f} {ipos[1]:.3f} 0" mass="0.06" diaginertia="0.0004 0.0004 0.0004"/>',
            f'        <joint name="joint_fin_{tag}" type="hinge" pos="0 0 0" axis="{axis[0]} {axis[1]} {axis[2]}" range="-0.38 0.38" armature="0.015" damping="1.2"/>',
            f'        <geom name="fin_hub_{tag}" type="capsule" fromto="{p_hub0[0]:.4f} {p_hub0[1]:.4f} 0 {p_hub1[0]:.4f} {p_hub1[1]:.4f} 0" size="0.011" material="tower_gunmetal" contype="0" conaffinity="0"/>',
            box_between(f"fin_frame_in_{tag}", p_in_l, p_in_r, 0.0032, 0.011, "titanium_nozzle"),
            box_between(f"fin_frame_out_{tag}", p_out_l, p_out_r, 0.0032, 0.011, "titanium_nozzle"),
            box_between(f"fin_frame_l_{tag}", p_in_l, p_out_l, 0.0032, 0.011, "titanium_nozzle"),
            box_between(f"fin_frame_r_{tag}", p_in_r, p_out_r, 0.0032, 0.011, "titanium_nozzle"),
        ])
        for idx, (r0, l0, r1, l1) in enumerate(diag_local):
            q0 = map_fin_pt(r0, l0, sx, sy)
            q1 = map_fin_pt(r1, l1, sx, sy)
            fin_lines.append(box_between(f"fin_vane_{tag}_{idx}", q0, q1, 0.0009, 0.0095, "galv_steel"))
        fin_lines.append("      </body>")

    fins_dome_xy = look_at_xyaxes([0.1556, 0.3818, 0.92], [0.0283, 0.0283, -0.45], [-0.4101, -1.0041, 0.0])
    skirt_down_xy = look_at_xyaxes([0.175, 0.0, 0.46], [0.05, 0.0, -1.65], [1.0, 0.0, 0.0])

    return f"""    <body name="booster" pos="0.0 0.0 0.88">
      <freejoint name="root"/>
      <inertial pos="0 0 -0.26" mass="41.2" diaginertia="6.25 6.25 0.45"/>

      <camera name="cam_onboard_fins" pos="0.1556 0.3818 0.92" xyaxes="{fins_dome_xy}" fovy="88"/>
      <camera name="cam_onboard_skirt" pos="0.175 0 0.46" xyaxes="{skirt_down_xy}" fovy="72"/>
      <geom name="cam_fairing_skirt" type="box" pos="0.162 0 0.485" size="0.015 0.014 0.022" material="slate_trim" contype="0" conaffinity="0"/>

      <geom name="booster_barrel" type="cylinder" pos="0 0 0.05" size="0.150 0.67" material="booster_steel"/>
      <geom name="booster_gold_band" type="cylinder" pos="0 0 0.34" size="0.1515 0.055" material="mat_gold" contype="0" conaffinity="0"/>
      <geom name="booster_nose" type="ellipsoid" pos="0 0 0.72" size="0.150 0.150 0.14" material="slate_trim" contype="0" conaffinity="0"/>

      <geom name="nozzle_throat" type="cylinder" pos="0 0 -0.68" size="0.045 0.03" material="titanium_nozzle" contype="0" conaffinity="0"/>
      <geom name="nozzle_bell" type="ellipsoid" pos="0 0 -0.68" size="0.078 0.078 0.07" material="titanium_nozzle" contype="0" conaffinity="0"/>
      <geom name="plume_core" type="capsule" pos="0 0 -1.10" size="0.045 0.35" material="mat_plume_core" rgba="1 1 1 0" contype="0" conaffinity="0"/>
      <geom name="plume_outer" type="capsule" pos="0 0 -1.35" size="0.080 0.60" material="mat_plume_outer" rgba="1 1 1 0" contype="0" conaffinity="0"/>
      <light name="plume_light" pos="0 0 -0.85" diffuse="0 0 0" specular="0 0 0" attenuation="0.2 0.1 0.02"/>

      <geom name="chine_px_body" type="box" pos="0.185 0 -0.34" size="0.038 0.007 0.26" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="chine_px_cap" type="capsule" pos="0.185 0 -0.08" euler="0 -0.42 0" size="0.007 0.075" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="chine_nx_body" type="box" pos="-0.185 0 -0.34" size="0.038 0.007 0.26" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="chine_nx_cap" type="capsule" pos="-0.185 0 -0.08" euler="0 0.42 0" size="0.007 0.075" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="chine_py_body" type="box" pos="0 0.185 -0.34" size="0.007 0.038 0.26" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="chine_py_cap" type="capsule" pos="0 0.185 -0.08" euler="0.42 0 0" size="0.007 0.075" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="chine_ny_body" type="box" pos="0 -0.185 -0.34" size="0.007 0.038 0.26" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="chine_ny_cap" type="capsule" pos="0 -0.185 -0.08" euler="-0.42 0 0" size="0.007 0.075" material="slate_trim" contype="0" conaffinity="0"/>

{chr(10).join(fin_lines)}

      <geom name="capture_collar" type="cylinder" pos="0 0 0.66" size="0.225 0.018" material="titanium_nozzle" friction="1.2 0.02 0.01" solref="0.015 1.0"/>
      <geom name="collar_lip_top" type="cylinder" pos="0 0 0.682" size="0.230 0.005" material="slate_trim" contype="0" conaffinity="0"/>
      <geom name="collar_lip_bot" type="cylinder" pos="0 0 0.638" size="0.230 0.005" material="slate_trim" contype="0" conaffinity="0"/>

      <site name="thrust_site" pos="0 0 -0.75" size="0.015" rgba="1 0.5 0 0"/>
      <site name="aero_cop_site" pos="0 0 -0.10" size="0.015" rgba="1 0.3 0.2 0"/>
      <site name="gridfin_site" pos="0 0 0.33" size="0.015" rgba="0 1 0.5 0"/>
      <site name="collar_sensor" pos="0 0 0.66" size="0.015" rgba="0.2 0.8 1 0"/>
    </body>"""


def build_scene_xml() -> str:
    tower_pad_xy = look_at_xyaxes([0.45, -0.82, 0.35], [1.15, 0.0, 2.35], [0.0, 0.0, 1.0])
    tower_top_xy = look_at_xyaxes([0.28, -0.35, 5.25], [1.15, 0.0, 3.10], [0.0, 0.0, 1.0])
    overview_xy = look_at_xyaxes([6.50, -7.50, 7.20], [-0.20, 0.0, 2.80], [0.0, 0.0, 1.0])
    hover_chop_xy = look_at_xyaxes([1.45, -1.65, 4.45], [-0.15, 0.0, 4.05], [0.0, 0.0, 1.0])
    hover_qtr_xy = look_at_xyaxes([2.80, -3.20, 5.40], [-0.25, 0.0, 3.40], [0.0, 0.0, 1.0])

    z_arm = 4.00
    x_piv = 0.36
    y_piv = 0.24

    return f"""<mujoco model="mini_mechazilla_6bay">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.80665" density="1.225" viscosity="1.8e-5" integrator="RK4" iterations="60"/>

  <statistic center="0 0 2.5" extent="0.5"/>

  <visual>
    <headlight diffuse="0.62 0.62 0.65" ambient="0.36 0.36 0.38" specular="0.25 0.25 0.25"/>
    <map znear="0.001" zfar="800"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.22 0.48 0.86" rgb2="0.72 0.86 0.98" width="512" height="512"/>
    <texture name="tex_ground" type="2d" builtin="checker" rgb1="0.22 0.29 0.20" rgb2="0.27 0.34 0.24" width="512" height="512"/>
    <texture name="tex_concrete" type="2d" builtin="flat" rgb1="0.62 0.60 0.56" width="32" height="32"/>
    <texture name="tex_gunmetal" type="2d" builtin="flat" rgb1="0.20 0.24 0.31" width="32" height="32"/>
    <texture name="tex_titanium" type="2d" builtin="flat" rgb1="0.68 0.56 0.38" width="32" height="32"/>
    <texture name="tex_steel" type="2d" builtin="flat" rgb1="0.76 0.78 0.81" width="32" height="32"/>
    <texture name="tex_gold" type="2d" builtin="flat" rgb1="0.92 0.66 0.18" width="32" height="32"/>

    <material name="ground_grid" texture="tex_ground" texrepeat="16 16" reflectance="0.0"/>
    <material name="concrete_pad" texture="tex_concrete" specular="0.15" shininess="0.20" reflectance="0.0"/>
    <material name="tower_gunmetal" texture="tex_gunmetal" specular="0.45" shininess="0.50" reflectance="0.0"/>
    <material name="galv_steel" texture="tex_steel" specular="0.55" shininess="0.55" reflectance="0.0"/>
    <material name="titanium_nozzle" texture="tex_titanium" specular="0.65" shininess="0.65" reflectance="0.0"/>
    <material name="booster_steel" texture="tex_steel" specular="0.60" shininess="0.65" reflectance="0.0"/>
    <material name="slate_trim" rgba="0.12 0.14 0.18 1" specular="0.45" shininess="0.55"/>
    <material name="mat_gold" texture="tex_gold" specular="0.80" shininess="0.80" reflectance="0.15"/>
    <material name="mat_hazard" rgba="0.94 0.72 0.10 1" specular="0.35" shininess="0.40"/>
    <material name="mat_signal_red" rgba="0.84 0.22 0.16 1" specular="0.45" shininess="0.50"/>
    <material name="mat_plume_core" rgba="1.0 0.96 0.86 1" emission="1.0" specular="0.0" shininess="0.0"/>
    <material name="mat_plume_outer" rgba="1.0 0.50 0.12 1" emission="0.85" specular="0.0" shininess="0.0"/>
  </asset>

  <worldbody>
    <light pos="4 -6 14" dir="-0.3 0.4 -1" directional="true" diffuse="0.85 0.85 0.88" specular="0.25 0.25 0.25"/>
    <light pos="-6 6 10" dir="0.4 -0.4 -1" directional="true" diffuse="0.35 0.38 0.42"/>

    <geom name="ground" type="plane" size="250 250 0.1" material="ground_grid" friction="1.1 0.02 0.01"/>
    <geom name="launch_apron" type="box" pos="-0.35 0 0.012" size="1.55 1.15 0.012" material="concrete_pad"/>

    <geom name="olm_ring" type="cylinder" pos="0 0 0.165" size="0.25 0.022" material="mat_hazard" contype="0" conaffinity="0"/>
    <geom name="olm_leg_1" type="cylinder" fromto="0.30 0.30 0.024 0.22 0.22 0.165" size="0.024" material="tower_gunmetal" contype="0" conaffinity="0"/>
    <geom name="olm_leg_2" type="cylinder" fromto="0.30 -0.30 0.024 0.22 -0.22 0.165" size="0.024" material="tower_gunmetal" contype="0" conaffinity="0"/>
    <geom name="olm_leg_3" type="cylinder" fromto="-0.30 0.30 0.024 -0.22 0.22 0.165" size="0.024" material="tower_gunmetal" contype="0" conaffinity="0"/>
    <geom name="olm_leg_4" type="cylinder" fromto="-0.30 -0.30 0.024 -0.22 -0.22 0.165" size="0.024" material="tower_gunmetal" contype="0" conaffinity="0"/>

    <camera name="cam_overview" pos="6.50 -7.50 7.20" xyaxes="{overview_xy}" fovy="60"/>
    <camera name="cam_hover_chopsticks" pos="1.45 -1.65 4.45" xyaxes="{hover_chop_xy}" fovy="58"/>
    <camera name="cam_hover_quarter" pos="2.80 -3.20 5.40" xyaxes="{hover_qtr_xy}" fovy="62"/>

    <body name="catch_tower" pos="-1.15 0 0">
      <camera name="cam_tower_pad_up" pos="0.45 -0.82 0.35" xyaxes="{tower_pad_xy}" fovy="68"/>
      <camera name="cam_tower_top" pos="0.28 -0.35 5.25" xyaxes="{tower_top_xy}" fovy="65"/>
      <geom name="tower_plinth" type="box" pos="0 0 0.10" size="0.32 0.34 0.10" material="concrete_pad"/>
{build_tower_xml()}

      <body name="mechazilla_carriage" pos="0 0 {z_arm:.4f}">
        <geom type="box" pos="0.02 0.29 0.13" size="0.30 0.022 0.022" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.02 -0.29 0.13" size="0.30 0.022 0.022" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.02 0.29 -0.13" size="0.30 0.022 0.022" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.02 -0.29 -0.13" size="0.30 0.022 0.022" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="-0.28 0 0.13" size="0.022 0.31 0.022" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="-0.28 0 -0.13" size="0.022 0.31 0.022" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.30 0 0.13" size="0.024 0.31 0.024" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="box" pos="0.30 0 -0.13" size="0.024 0.31 0.024" material="tower_gunmetal" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="{x_piv:.4f} {y_piv:.4f} 0" size="0.032 0.14" material="galv_steel" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="{x_piv:.4f} {-y_piv:.4f} 0" size="0.032 0.14" material="galv_steel" contype="0" conaffinity="0"/>
      </body>

{build_arm_xml("left", +1.0, x_piv, y_piv, z_arm)}

{build_arm_xml("right", -1.0, x_piv, y_piv, z_arm)}
    </body>

{build_booster_xml()}
  </worldbody>

  <actuator>
    <position name="act_arm_left" joint="hinge_left" kp="720" forcerange="-420 420" ctrlrange="0 0.50"/>
    <position name="act_arm_right" joint="hinge_right" kp="720" forcerange="-420 420" ctrlrange="0 0.50"/>
    <position name="act_fin_px" joint="joint_fin_px" kp="18" forcerange="-12 12" ctrlrange="-0.38 0.38"/>
    <position name="act_fin_nx" joint="joint_fin_nx" kp="18" forcerange="-12 12" ctrlrange="-0.38 0.38"/>
    <position name="act_fin_py" joint="joint_fin_py" kp="18" forcerange="-12 12" ctrlrange="-0.38 0.38"/>
    <position name="act_fin_ny" joint="joint_fin_ny" kp="18" forcerange="-12 12" ctrlrange="-0.38 0.38"/>
  </actuator>
</mujoco>
"""


def main() -> None:
    out_path = Path("assets/scene.xml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_scene_xml(), encoding="utf-8")
    print(f"Generated clean 6-bay Mini-Mechazilla {out_path}")


if __name__ == "__main__":
    main()
