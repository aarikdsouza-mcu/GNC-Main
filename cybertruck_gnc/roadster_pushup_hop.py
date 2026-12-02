import time, mujoco, mujoco.viewer, numpy as np

G0, MASS_DRY, TANK_INIT = 9.81, 10.53, 0.135
F_MAX = 50.8
FZ = F_MAX * np.cos(np.deg2rad(15.0))
F_Z_MAX = 4.0 * FZ
MDOT_MAX = F_MAX / (68.0 * G0)

B_INV = np.linalg.inv(np.array([
    [ FZ,      FZ,      FZ,      FZ     ],
    [ 10.077, -10.077,  10.077, -10.077 ],
    [-19.628, -19.628,  19.628,  19.628 ],
    [  5.260,  -5.260,  -5.260,   5.260 ],
]))

def quat_to_euler(q):
    w, x, y, z = q
    return np.array([
        np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)),
        np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0)),
        np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)),
    ])

def allocate(fz, tau):
    return np.clip(B_INV @ np.array([fz, tau[0], tau[1], tau[2]]), 0.0, 1.0)

def draw_plumes(v, d, u):
    if not hasattr(v, "user_scn"): return
    v.user_scn.ngeom = 0
    for i, s in enumerate(["thruster_fl", "thruster_fr", "thruster_rl", "thruster_rr"]):
        if u[i] < 0.05: continue
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s)
        p, R = d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3)
        c = 0.2618 if i in (0, 2) else -0.2618
        g = v.user_scn.geoms[v.user_scn.ngeom]
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.015, p, p + (R @ [0, np.sin(c), -np.cos(c)]) * (0.1 + 0.4 * u[i]))
        g.rgba[:] = [1.0, 0.45, 0.08, 0.85]
        v.user_scn.ngeom += 1

model = mujoco.MjModel.from_xml_path("roadster_1_5.xml")
data = mujoco.MjData(model)
bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "roadster")
reset_req = False

def key_cb(k):
    global reset_req
    if k in (ord('R'), ord('r'), 259): reset_req = True

def update_hud(v, h, vz, eul, m_prop, mode, apex, peak_g):
    if not hasattr(v, "set_texts"): return
    gas = 100.0 * m_prop / (2.0 * TANK_INIT)
    f = mujoco.mjtFontScale.mjFONTSCALE_150
    v.set_texts([
        (f, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"AGL: {h:.2f} m | Vz: {vz:+.2f} m/s\nApex: {apex:.2f} m | Peak: {peak_g:.2f} g", ""),
        (f, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, f"N2 GAS: {gas:.0f}% ({int(30*gas)} psi) | {mode}", ""),
        (f, mujoco.mjtGridPos.mjGRID_TOPRIGHT, f"R/P/Y: {np.degrees(eul[0]):+.1f}/{np.degrees(eul[1]):+.1f}/{np.degrees(eul[2]):+.1f} deg\n[R] Reset Burst", ""),
    ])

def run_sim():
    global reset_req
    with mujoco.viewer.launch_passive(model, data, key_callback=key_cb) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.4, -18.0, 135.0
        while v.is_running():
            mujoco.mj_resetData(model, data)
            m_prop, mode, t_burn, t_land, apex, peak_g, logged = 2.0 * TANK_INIT, "ARMED", 0.0, 0.0, 0.0, 0.0, False
            dt, step, t_start = model.opt.timestep, 0, time.perf_counter()
            while v.is_running() and not reset_req:
                step += 1
                pos, eul = data.qpos[:3].copy(), quat_to_euler(data.qpos[3:7])
                vel, omg = data.qvel[:3].copy(), data.qvel[3:6].copy()
                h, m_tot = max(0.0, pos[2] - 0.111), MASS_DRY + m_prop
                model.body_mass[bid] = m_tot
                if mode == "ARMED":
                    fz = 0.0
                    if data.time >= 0.4: mode = "LAUNCH_POP"
                elif mode == "LAUNCH_POP":
                    fz, t_burn = F_Z_MAX, t_burn + dt
                    if t_burn >= 0.095: mode = "COAST"
                elif mode == "COAST":
                    fz = 0.0
                    if vel[2] < -0.25 and h <= 0.028: mode = "CUSHION_PULSE"
                elif mode == "CUSHION_PULSE":
                    fz, t_land = F_Z_MAX, t_land + dt
                    if t_land >= 0.030 or h <= 0.004: mode, fz = "LANDED", 0.0
                else:
                    fz = 0.0
                deadband = (mode == "COAST" and np.max(np.abs(eul)) < 0.07)
                tau = np.zeros(3) if deadband else np.array([-9.0*eul[0]-1.8*omg[0], -28.0*eul[1]-6.5*omg[1], -24.0*eul[2]-6.0*omg[2]])
                u = np.zeros(4) if (fz <= 0.0 and deadband or m_prop <= 0.0) else allocate(fz, tau)
                data.ctrl[:] = u
                m_prop = max(0.0, m_prop - np.sum(u) * MDOT_MAX * dt)
                mujoco.mj_step(model, data)
                if mode != "ARMED": apex = max(apex, h)
                if mode in ("CUSHION_PULSE", "LANDED") and h <= 0.025: peak_g = max(peak_g, abs(data.qacc[2] + G0) / G0)
                if mode == "LANDED" and not logged:
                    logged = True
                    print(f"[BURST HOP] Apex={apex:.2f}m | Peak={peak_g:.2f}g | N2 Left={100*m_prop/(2*TANK_INIT):.1f}%")
                if step % 8 == 0:
                    draw_plumes(v, data, u)
                    update_hud(v, h, vel[2], eul, m_prop, mode, apex, peak_g)
                    v.cam.lookat[:] = pos; v.sync()
                rem = (t_start + data.time) - time.perf_counter()
                if rem > 0: time.sleep(rem)
            reset_req = False

if __name__ == "__main__": run_sim()
