import io, json, time, threading, webbrowser, mujoco, numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer
from PIL import Image

MASS, MAX_T, MIN_T, RAD, TAU = 1.597, 30.5, 5.5, 0.0635, 0.032

XML = """<mujoco model="sprite_web_gcs">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><headlight diffuse="0.68 0.68 0.70" ambient="0.38 0.38 0.40"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.42 0.56 0.72" rgb2="0.68 0.76 0.85" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.32 0.36 0.31" rgb2="0.38 0.42 0.37" width="256" height="256"/>
    <material name="gmat" texture="grid" texrepeat="16 16"/>
  </asset>
  <worldbody>
    <light pos="3 -4 12" dir="-0.3 0.4 -1" diffuse="0.78 0.76 0.74"/>
    <geom type="plane" size="16 16 0.1" material="gmat" friction="0.95 0.01 0.01"/>
    <geom type="cylinder" pos="0 0 0.004" size="0.42 0.004" rgba="0.25 0.28 0.32 1"/>
    <geom type="cylinder" pos="1.4 0 0.004" size="0.45 0.004" rgba="0.95 0.45 0.1 1"/>
    <geom type="sphere" pos="-0.5 -0.5 0.01" size="0.025" contype="0" conaffinity="0" rgba="0.95 0.95 0.95 1"/>
    <geom type="capsule" fromto="-0.5 -0.5 0.01 0.1 -0.5 0.01" size="0.012" contype="0" conaffinity="0" rgba="0.95 0.15 0.15 1"/>
    <geom type="capsule" fromto="-0.5 -0.5 0.01 -0.5 0.1 0.01" size="0.012" contype="0" conaffinity="0" rgba="0.15 0.90 0.25 1"/>
    <geom type="capsule" fromto="-0.5 -0.5 0.01 -0.5 -0.5 0.61" size="0.012" contype="0" conaffinity="0" rgba="0.15 0.45 0.98 1"/>
    <body name="vtol" pos="0 0 0.28">
      <freejoint/>
      <geom type="cylinder" size="0.068 0.16" mass="0.38" rgba="0.92 0.94 0.96 0.48"/>
      <geom type="cylinder" pos="0 0 0.02" size="0.016 0.038" mass="0.80" rgba="0.16 0.16 0.19 1"/>
      <geom name="plume" type="capsule" fromto="0 0 -0.17 0 0 -0.40" size="0.045" mass="0.001" contype="0" conaffinity="0" rgba="1 0.5 0.08 0"/>
      <geom type="cylinder" pos="0 0 0.08" size="0.045 0.035" mass="0.28" rgba="0.2 0.2 0.25 0.8"/><site name="noz" pos="0 0 -0.16"/><site name="imu" pos="0 0 0.04"/>
      <body pos="0.032 0 -0.11"><joint name="j0" axis="1 0 0" range="-32 32" damping="0.12"/><geom type="box" pos="0 0 -0.022" size="0.026 0.002 0.022" mass="0.012" rgba="0.05 0.65 0.98 1"/></body>
      <body pos="-0.016 0.028 -0.11" euler="0 0 120"><joint name="j1" axis="1 0 0" range="-32 32" damping="0.12"/><geom type="box" pos="0 0 -0.022" size="0.026 0.002 0.022" mass="0.012" rgba="0.05 0.65 0.98 1"/></body>
      <body pos="-0.016 -0.028 -0.11" euler="0 0 240"><joint name="j2" axis="1 0 0" range="-32 32" damping="0.12"/><geom type="box" pos="0 0 -0.022" size="0.026 0.002 0.022" mass="0.012" rgba="0.05 0.65 0.98 1"/></body>
      <geom type="capsule" fromto="0.048 0.048 -0.10 0.125 0.125 -0.27" size="0.006" mass="0.025" rgba="0.15 0.15 0.17 1"/><site name="f1" pos="0.125 0.125 -0.27" size="0.015"/>
      <geom type="capsule" fromto="-0.048 0.048 -0.10 -0.125 0.125 -0.27" size="0.006" mass="0.025" rgba="0.15 0.15 0.17 1"/><site name="f2" pos="-0.125 0.125 -0.27" size="0.015"/>
      <geom type="capsule" fromto="-0.048 -0.048 -0.10 -0.125 -0.125 -0.27" size="0.006" mass="0.025" rgba="0.15 0.15 0.17 1"/><site name="f3" pos="-0.125 -0.125 -0.27" size="0.015"/>
      <geom type="capsule" fromto="0.048 -0.048 -0.10 0.125 -0.125 -0.27" size="0.006" mass="0.025" rgba="0.15 0.15 0.17 1"/><site name="f4" pos="0.125 -0.125 -0.27" size="0.015"/>
    </body>
  </worldbody>
  <actuator><position joint="j0" kp="5.0" forcerange="-1.32 1.32" ctrlrange="-0.55 0.55"/><position joint="j1" kp="5.0" forcerange="-1.32 1.32" ctrlrange="-0.55 0.55"/><position joint="j2" kp="5.0" forcerange="-1.32 1.32" ctrlrange="-0.55 0.55"/></actuator>
  <sensor><accelerometer site="imu" noise="0.03"/><gyro site="imu" noise="0.002"/><framequat objtype="site" objname="imu" noise="0.0005"/><touch site="f1"/><touch site="f2"/><touch site="f3"/><touch site="f4"/></sensor>
</mujoco>"""

lock = threading.Lock()
cmd = {"launch": False, "reset": False, "abort": False}
pkt = {"t":0.0,"phase":"Ground Idle State","bat_v":25.2,"th_pct":0.0,"acc":[0.0,0.0,9.81],"gyr":[0.0,0.0,0.0],"att":[0.0,0.0,0.0],"pos":[0.0,0.0,0.28],"vel":[0.0,0.0,0.0],"vanes":[0.0,0.0,0.0]}
frame_jpg = b""

def sim_worker():
    global pkt, frame_jpg
    m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
    renderer = mujoco.Renderer(m, height=480, width=640)
    cam = mujoco.MjvCamera()
    vid, nid, pid = mujoco.mj_name2id(m,1,"vtol"), mujoco.mj_name2id(m,6,"noz"), mujoco.mj_name2id(m,5,"plume")
    cam.type, cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, vid, 1.85, 90, -22
    T = [(float(-np.sin(np.deg2rad(a))), float(np.cos(np.deg2rad(a)))) for a in (0, 120, 240)]
    thrust = fgx = fgy = fgz = int_p = int_r = int_z = ax_m = ay_m = az_m = 0.0
    flight_t0 = None; landed = abort_mode = False; step = 0

    while True:
        t0 = time.time()
        with lock:
            if cmd["reset"]:
                mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
                thrust = fgx = fgy = fgz = int_p = int_r = int_z = 0.0
                flight_t0 = None; landed = abort_mode = False
                cmd["reset"] = cmd["launch"] = cmd["abort"] = False
            if cmd["launch"] and flight_t0 is None:
                flight_t0 = float(d.time); cmd["launch"] = False
            if cmd["abort"] and flight_t0 is not None:
                abort_mode = True; cmd["abort"] = False

        t = float(d.time)
        ft = (t - flight_t0) if flight_t0 is not None else -1.0
        x, y, z, _, _, _, _, d0, d1, d2 = d.qpos
        vx, vy, vz, _, _, _, _, _, _ = d.qvel
        ax, ay, az, gx, gy, gz, qw, qx, qy, qz, f1, f2, f3, f4 = d.sensordata
        roll  = float(np.arctan2(2*(qw*qx+qy*qz), 1-2*(qx*qx+qy*qy)))
        pitch = float(np.arcsin(np.clip(2*(qw*qy-qz*qx), -1, 1)))
        yaw   = float(np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz)))

        fgx += 0.42 * (float(gx) - fgx)
        fgy += 0.42 * (float(gy) - fgy)
        fgz += 0.42 * (float(gz) - fgz)

        armed = flight_t0 is not None and not landed
        landing = armed and (ft >= 4.4 or abort_mode)
        max_f = max(float(f1), float(f2), float(f3), float(f4))
        if landing and float(z) < 0.295 and max_f > 1.5:
            landed, thrust = True, 0.0

        if not armed or landed:
            d.ctrl[:] = [0.0, 0.0, 0.0]; thrust = 0.0
        else:
            if step % 10 == 0:
                tx_ref = float(x) if abort_mode else (1.4 if ft >= 1.6 else 0.0)
                tz_ref = 0.27 if landing else 1.80
                vz_ref = (-0.22 if float(z) < 0.60 else -0.55) if landing else 0.0
                ax_m = float(np.clip(2.1*(tx_ref - float(x)) - 2.8*float(vx), -2.8, 2.8))
                ay_m = float(np.clip(2.1*(0.0    - float(y)) - 2.8*float(vy), -2.8, 2.8))
                az_m = float(np.clip(2.4*(tz_ref - float(z)) + 3.8*(vz_ref - float(vz)), -1.8, 1.8))

            dp = float(np.clip(np.arctan2( ax_m, 9.81 + az_m), -0.26, 0.26))
            dr = float(np.clip(np.arctan2(-ay_m, 9.81 + az_m), -0.26, 0.26))

            int_p = float(np.clip(int_p + (dp - pitch)*0.002, -0.06, 0.06))
            int_r = float(np.clip(int_r + (dr - roll )*0.002, -0.06, 0.06))

            up =  1.45*(dp - pitch) + 0.35*int_p - 0.28*fgy
            ur = -1.45*(dr - roll ) - 0.35*int_r + 0.28*fgx
            uy =  0.85*(0.0 - yaw )              - 0.22*fgz

            sc = float(np.clip((float(z)-0.28)/0.14, 0.15, 1.0)) if landing else 1.0
            tgt = np.clip([sc*(tx*up + ty*ur + uy) for tx, ty in T], -0.48, 0.48)
            d.ctrl[:] = np.clip(tgt, d.ctrl - 7.5*0.002, d.ctrl + 7.5*0.002)

            z_err = (0.27 if landing else 1.80) - float(z)
            if abs(z_err) < 0.25:
                int_z = float(np.clip(int_z + z_err*0.002, -0.8, 0.8))
            fz_req = MASS*(9.81 + az_m + 0.9*int_z)/max(float(np.cos(pitch)*np.cos(roll)), 0.85)
            thrust += (0.002/TAU)*(float(np.clip(fz_req, MIN_T, MAX_T*0.95)) - thrust)

        eff_t = thrust / max(1.0 - (RAD/(4.0*max(float(z)-0.16, 0.08)))**2, 0.85)
        m.geom_rgba[pid,3] = 0.42*(eff_t/MAX_T)
        vf = lambda a: 0.22*float(np.sin(2.4*float(a)))
        fb = np.array([-eff_t*sum(vf(dj)*tx for dj,(tx,_) in zip((d0,d1,d2),T)),
                       -eff_t*sum(vf(dj)*ty for dj,(_,ty) in zip((d0,d1,d2),T)),
                       eff_t])
        rot = d.xmat[vid].reshape(3,3)
        fw, tw = rot@fb, rot@np.array([0, 0, -eff_t*0.02*(float(d0)+float(d1)+float(d2))/3.0])
        v_rel = np.array([-float(vx), -float(vy), -float(vz)])
        fa = 0.5*1.225*1.05*0.048*np.linalg.norm(v_rel)*v_rel
        d.xfrc_applied[vid,:3], d.xfrc_applied[vid,3:] = fw+fa, tw+np.cross(d.site_xpos[nid]-d.xipos[vid],fw)
        mujoco.mj_step(m, d); step += 1

        if step % 16 == 0:
            renderer.update_scene(d, camera=cam)
            buf = io.BytesIO(); Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=75)
            phase = "Landed / Safe" if landed else ("Abort Descent" if abort_mode else ("Terminal Descent" if landing else ("Lateral Divert" if ft >= 1.6 else ("Powered Ascent" if armed else "Ground Idle State"))))
            th_pct = round(eff_t/MAX_T*100.0, 1)
            with lock:
                frame_jpg = buf.getvalue()
                pkt = {"t":round(max(0.0,ft),2),"phase":phase,"th_pct":th_pct,"bat_v":round(25.2-1.4*(th_pct/100.0)-0.04*max(0,ft),2),
                       "acc":[round(float(ax),2),round(float(ay),2),round(float(az),2)],
                       "gyr":[round(float(np.rad2deg(gx)),2),round(float(np.rad2deg(gy)),2),round(float(np.rad2deg(gz)),2)],
                       "att":[round(float(np.rad2deg(roll)),2),round(float(np.rad2deg(pitch)),2),round(float(np.rad2deg(yaw)),2)],
                       "pos":[round(float(x),2),round(float(y),2),round(float(z),2)],
                       "vel":[round(float(vx),2),round(float(vy),2),round(float(vz),2)],
                       "vanes":[round(float(np.rad2deg(d0)),1),round(float(np.rad2deg(d1)),1),round(float(np.rad2deg(d2)),1)]}
        if (dt := 0.002-(time.time()-t0)) > 0: time.sleep(dt)

HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>SPRITE Mission Control</title><style>
*{box-sizing:border-box;margin:0;padding:0}body{background:#090b0e;color:#e2e8f0;font-family:monospace;padding:6px;font-size:11px;overflow:hidden}
.top{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;height:120px;margin-bottom:5px}
.main{display:grid;grid-template-columns:235px 1fr 235px;gap:5px;height:calc(100vh - 137px)}
.col{display:flex;flex-direction:column;gap:5px}.box{background:#111419;border:1px solid #2b313c;padding:5px;display:flex;flex-direction:column}
.t{font-size:10px;color:#94a3b8;text-align:center;border-bottom:1px solid #222730;margin-bottom:3px;font-weight:bold}
canvas{width:100%;flex:1;background:#07090c;display:block}.kv{display:grid;grid-template-columns:1fr 1fr;gap:2px 6px;font-size:10px}
.hdr{background:#1c212b;border:1px solid #384152;padding:6px;text-align:center;font-weight:bold;font-size:12px}
.btns{display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px}
button{border:none;padding:8px 4px;font-family:monospace;font-weight:bold;cursor:pointer;border-radius:3px;color:#fff;font-size:11px}
.b-go{background:#16a34a}.b-ab{background:#dc2626}.b-rs{background:#334155}
.cam-box{background:#000;border:1px solid #2b313c;position:relative;display:flex;align-items:center;justify-content:center;overflow:hidden}
.cam-box img{width:100%;height:100%;object-fit:contain}
.sub{position:absolute;bottom:14px;background:rgba(0,0,0,0.75);padding:6px 14px;border-radius:4px;font-size:13px;border:1px solid #334155}
</style></head><body>
<div class="top">
  <div class="box"><div class="t">IMU Gyros (d/s)</div><canvas id="gyr"></canvas></div>
  <div class="box"><div class="t">IMU Accels (m/s²)</div><canvas id="acc"></canvas></div>
  <div class="box"><div class="t">Orient X (Roll°)</div><canvas id="ox"></canvas></div>
  <div class="box"><div class="t">Orient Y (Pitch°)</div><canvas id="oy"></canvas></div>
  <div class="box"><div class="t">Orient Z (Yaw°)</div><canvas id="oz"></canvas></div>
</div>
<div class="main">
  <div class="col">
    <div class="hdr" id="ph">Ground Idle State</div>
    <div class="btns">
      <button class="b-go" onclick="fetch('/cmd?c=launch')">LAUNCH</button>
      <button class="b-ab" onclick="fetch('/cmd?c=abort')">ABORT</button>
      <button class="b-rs" onclick="fetch('/cmd?c=reset')">RESET</button>
    </div>
    <div class="box"><div class="kv" id="st"></div></div>
    <div class="box" style="flex:1"><div class="t">Altitude (m)</div><canvas id="alt"></canvas></div>
    <div class="box" style="flex:1"><div class="t">XY Pos (m)</div><canvas id="pos"></canvas></div>
    <div class="box" style="flex:1"><div class="t">XY Vel (m/s)</div><canvas id="vel"></canvas></div>
  </div>
  <div class="cam-box"><img id="cam" src="/frame"/><div class="sub" id="sub">Ready on Pad — Click LAUNCH</div></div>
  <div class="col">
    <div class="box" style="text-align:center;padding:8px"><b style="font-size:20px;letter-spacing:2px">SPRITE</b><span style="color:#94a3b8">COAXIAL 6-DOF</span><b id="met">MET: 00:00.00</b></div>
    <div class="box"><div class="t">TVC Vanes (120°)</div><div class="kv" id="tvc"></div></div>
    <div class="box" style="height:105px"><div class="t">Throttle (%)</div><canvas id="thr"></canvas></div>
    <div class="box" style="flex:1"><div class="t">Raw Telemetry</div><div class="kv" id="raw"></div></div>
  </div>
</div>
<script>
const N=100, B={gx:Array(N).fill(0),gy:Array(N).fill(0),gz:Array(N).fill(0),ax:Array(N).fill(0),ay:Array(N).fill(0),az:Array(N).fill(9.8),ox:Array(N).fill(0),oy:Array(N).fill(0),oz:Array(N).fill(0),alt:Array(N).fill(0),px:Array(N).fill(0),py:Array(N).fill(0),vx:Array(N).fill(0),vy:Array(N).fill(0),thr:Array(N).fill(0)};
const P=(k,v)=>{B[k].push(v);B[k].shift()};
let frameBusy=false;
const camEl=document.getElementById('cam');
camEl.onload=camEl.onerror=()=>{frameBusy=false};
function plot(id,S,mn,mx){
  const c=document.getElementById(id);c.width=c.clientWidth;c.height=c.clientHeight;
  const x=c.getContext('2d'),w=c.width,h=c.height;x.clearRect(0,0,w,h);
  S.forEach(([a,col])=>{x.strokeStyle=col;x.lineWidth=1.5;x.beginPath();a.forEach((v,i)=>{const px=i/(N-1)*w,py=h-(Math.max(mn,Math.min(mx,v))-mn)/(mx-mn)*h;i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()});
}
setInterval(async()=>{
  try{
    const d=await(await fetch('/d')).json(),[ax,ay,az]=d.acc,[gx,gy,gz]=d.gyr,[rl,pt,yw]=d.att,[px,py,pz]=d.pos,[vx,vy,vz]=d.vel,[v0,v1,v2]=d.vanes;
    P('gx',gx);P('gy',gy);P('gz',gz);P('ax',ax);P('ay',ay);P('az',az);P('ox',rl);P('oy',pt);P('oz',yw);P('alt',Math.max(0,pz-0.28));P('px',px);P('py',py);P('vx',vx);P('vy',vy);P('thr',d.th_pct);
    document.getElementById('ph').textContent=d.phase;document.getElementById('met').textContent='MET: '+d.t.toFixed(2)+'s';
    document.getElementById('st').innerHTML=`<span>Batt:${d.bat_v}V</span><span>Rate:31Hz</span><span>Mass:1.60kg</span><span>Sig:-33dBm</span>`;
    document.getElementById('tvc').innerHTML=`<span>V0:${v0}°</span><span>V1:${v1}°</span><span>V2:${v2}°</span><span style="color:#34d399">MPC+PID</span>`;
    document.getElementById('raw').innerHTML=[['gx',gx],['ax',ax],['gy',gy],['ay',ay],['gz',gz],['az',az],['px',px],['vx',vx],['py',py],['vy',vy],['pz',pz],['vz',vz]].map(([k,v])=>`<span>${k}: <b>${v}</b></span>`).join('');
    document.getElementById('sub').textContent=`${d.phase} | Alt: ${(pz-0.28).toFixed(2)} m | X: ${px.toFixed(2)} m | Pitch: ${pt.toFixed(1)}°`;
    if(!frameBusy){frameBusy=true;camEl.src='/frame?t='+Date.now();}
    plot('gyr',[[B.gx,'#ef4444'],[B.gy,'#22c55e'],[B.gz,'#38bdf8']],-40,40);plot('acc',[[B.ax,'#ef4444'],[B.ay,'#22c55e'],[B.az,'#38bdf8']],-5,22);
    plot('ox',[[B.ox,'#eab308']],-15,15);plot('oy',[[B.oy,'#eab308']],-15,15);plot('oz',[[B.oz,'#eab308']],-15,15);
    plot('alt',[[B.alt,'#38bdf8']],0,2);plot('pos',[[B.px,'#ef4444'],[B.py,'#22c55e']],-0.5,1.8);plot('vel',[[B.vx,'#ef4444'],[B.vy,'#22c55e']],-1.5,1.5);plot('thr',[[B.thr,'#34d399']],0,100);
  }catch(e){}
},35);
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/cmd?c="):
            c = self.path.partition("=")[2]
            with lock:
                if c in cmd: cmd[c] = True
            self.send_response(200); self.end_headers()
        elif self.path == "/d":
            with lock: body = json.dumps(pkt).encode()
            self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(body)
        elif self.path.startswith("/frame"):
            with lock: img = frame_jpg
            self.send_response(200); self.send_header("Content-Type","image/jpeg"); self.end_headers(); self.wfile.write(img)
        else:
            self.send_response(200); self.send_header("Content-Type","text/html"); self.end_headers(); self.wfile.write(HTML.encode())
    def log_message(self,*a):pass

class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True

threading.Thread(target=sim_worker, daemon=True).start()
webbrowser.open("http://127.0.0.1:8080")
ReusableHTTPServer(("127.0.0.1", 8080), H).serve_forever()
