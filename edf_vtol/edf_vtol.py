import sys, time, json, struct, random, argparse, threading, collections, webbrowser
import mujoco, mujoco.viewer, numpy as np
from http.server import BaseHTTPRequestHandler, HTTPServer

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

# Exact sum of XML body/geom masses:
# 0.253 (shroud) + 0.240 (coaxial pod) + 2*0.120 (side 4S packs) + 2*0.015 (side trays)
# + 0.042 (FC bridge) + 0.012 (off-axis SiK/GPS mast) + 0.002 (rotors) + 0.001 (plume)
# + 3*0.008 (vanes) + 4*0.02125 (legs) = 0.920 kg
MASS, MAX_T_NOM, MIN_T, RAD = 0.920, 18.5, 2.5, 0.059
TAU_UP, TAU_DN = 0.030, 0.048
A_DUCT = np.pi * RAD**2
RHO = 1.225
MAX_VANE_RAD = np.deg2rad(15.0)  # +-15 deg flat-plate vane limit (0.2618 rad)

# Binary Serial Protocols (Little-Endian + CRC16-CCITT):
FMT_TLM = "<2sHHBbHBhhhhhhhhhB"       # 32B SiK 433 MHz Telemetry (FC -> GCS @ 33.3 Hz)
FMT_CMD = "<2sHBB"                     # 8B SiK 433 MHz Uplink Command (GCS -> FC)
FMT_HITL_SENS = "<2sHHhhhhhhHhhHBB"    # 30B HITL Sensor Packet (MuJoCo -> SpeedyBee @ 500 Hz)
FMT_HITL_ACT = "<2sHHHhhhBB"           # 18B HITL Actuator Packet (SpeedyBee -> MuJoCo @ 500 Hz)

CMD_HEARTBEAT, CMD_LAUNCH, CMD_ABORT, CMD_RESET = 0x00, 0x01, 0x02, 0x03

PHASES = [
    "PAD IDLE (WAIT CMD)",
    "POWERED ASCENT",
    "LATERAL DIVERT",
    "TERMINAL DESCENT",
    "ABORT DESCENT",
    "RF LOSS FAILSAFE",
    "LANDED / CUTOFF",
]

def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    return crc

class BiquadLPF3:
    """2nd-order Butterworth low-pass filter (75 Hz @ 500 Hz sample rate) for 3-axis IMU."""
    def __init__(self, fc=75.0, fs=500.0):
        w0 = 2.0 * np.pi * fc / fs
        alpha = np.sin(w0) / np.sqrt(2.0)
        cw = np.cos(w0)
        a0 = 1.0 + alpha
        self.b0 = ((1.0 - cw) * 0.5) / a0
        self.b1 = (1.0 - cw) / a0
        self.b2 = self.b0
        self.a1 = (-2.0 * cw) / a0
        self.a2 = (1.0 - alpha) / a0
        self.x1 = np.zeros(3); self.x2 = np.zeros(3)
        self.y1 = np.zeros(3); self.y2 = np.zeros(3)

    def reset(self, val=None):
        v = np.zeros(3) if val is None else val.copy()
        self.x1[:] = v; self.x2[:] = v; self.y1[:] = v; self.y2[:] = v

    def step(self, x):
        y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2
        self.x2[:] = self.x1; self.x1[:] = x
        self.y2[:] = self.y1; self.y1[:] = y
        return y

class SiKRadio433:
    """Simulates a 100mW 433 MHz SiK FHSS radio link when hardware SiK is not attached."""
    def __init__(self, baud=57600, air_kbps=64):
        self.baud = baud
        self.byte_time = 10.0 / baud
        self.air_byte_time = 8.0 / (air_kbps * 1000.0) * 1.45
        self.dl_queue = collections.deque()
        self.ul_queue = collections.deque()
        self.rx_packets = 0
        self.drop_packets = 0
        self.blackout_until = 0.0
        self.rng = random.Random(433)

    def reset_stats(self):
        self.dl_queue.clear()
        self.ul_queue.clear()
        self.rx_packets = 0
        self.drop_packets = 0
        self.blackout_until = 0.0

    def _rssi_at_dist(self, dist_m: float) -> int:
        d = max(dist_m, 0.5)
        rssi = -48.0 - 22.0 * np.log10(d) + self.rng.gauss(0.0, 1.8)
        return int(np.clip(round(rssi), -115, -35))

    def send_downlink(self, sim_t: float, frame: bytes, dist_m: float):
        if sim_t < self.blackout_until:
            self.drop_packets += 1
            return
        rssi = self._rssi_at_dist(dist_m)
        p_drop = 0.015 if rssi > -90 else min(0.85, 0.015 + (-90 - rssi) * 0.04)
        if self.rng.random() < p_drop:
            self.drop_packets += 1
            return
        latency = len(frame) * (self.byte_time + self.air_byte_time) + self.rng.uniform(0.014, 0.026)
        self.dl_queue.append((sim_t + latency, frame, rssi, latency * 1000.0))

    def poll_downlink(self, sim_t: float):
        out = []
        while self.dl_queue and self.dl_queue[0][0] <= sim_t:
            _, frame, rssi, lat_ms = self.dl_queue.popleft()
            if len(frame) >= 4 and crc16_ccitt(frame[:-2]) == struct.unpack("<H", frame[-2:])[0]:
                self.rx_packets += 1
                out.append((frame, rssi, lat_ms))
        return out

    def send_uplink(self, sim_t: float, frame: bytes):
        if sim_t < self.blackout_until or self.rng.random() < 0.015:
            return
        latency = len(frame) * (self.byte_time + self.air_byte_time) + self.rng.uniform(0.015, 0.028)
        self.ul_queue.append((sim_t + latency, frame))

    def poll_uplink(self, sim_t: float):
        out = []
        while self.ul_queue and self.ul_queue[0][0] <= sim_t:
            _, frame = self.ul_queue.popleft()
            if len(frame) >= 4 and crc16_ccitt(frame[:-2]) == struct.unpack("<H", frame[-2:])[0]:
                out.append(frame)
        return out

class HITLSerialBridge:
    """Manages USB VCP connection to SpeedyBee F405 Wing + optional physical 433 MHz SiK dongle."""
    def __init__(self, fc_port: str, fc_baud: int = 921600, sik_port: str = None, sik_baud: int = 57600):
        if serial is None:
            raise RuntimeError("pyserial is required for HITL mode. Install with: pip install pyserial")
        self.fc_ser = serial.Serial(fc_port, fc_baud, timeout=0)
        self.sik_ser = serial.Serial(sik_port, sik_baud, timeout=0) if sik_port else None
        self.fc_buf = bytearray()
        self.sik_buf = bytearray()
        self.act_rx_count = 0
        self.act_crc_err = 0
        self.sik_rx_count = 0
        self.sik_drop_count = 0
        self.last_act = (0.0, 0.0, 0.0, 0.0, 0.0, 0, False)

    def send_sensors(self, pkt_bytes: bytes):
        self.fc_ser.write(pkt_bytes)

    def poll_actuators(self):
        data = self.fc_ser.read(512)
        if data:
            self.fc_buf.extend(data)
        updated = False
        while len(self.fc_buf) >= 18:
            if self.fc_buf[0] != 0xAA or self.fc_buf[1] != 0x57:
                del self.fc_buf[0]
                continue
            frame = bytes(self.fc_buf[:18])
            del self.fc_buf[:18]
            if crc16_ccitt(frame[:-2]) == struct.unpack("<H", frame[-2:])[0]:
                _, _, t_top, t_bot, v0_cd, v1_cd, v2_cd, ph_id, armed_b = struct.unpack(FMT_HITL_ACT, frame[:-2])
                self.last_act = (
                    t_top / 10000.0,
                    t_bot / 10000.0,
                    np.deg2rad(v0_cd / 100.0),
                    np.deg2rad(v1_cd / 100.0),
                    np.deg2rad(v2_cd / 100.0),
                    min(ph_id, len(PHASES) - 1),
                    bool(armed_b),
                )
                self.act_rx_count += 1
                updated = True
            else:
                self.act_crc_err += 1
        return updated, self.last_act

    def send_sik_uplink(self, cmd_frame: bytes):
        if self.sik_ser:
            self.sik_ser.write(cmd_frame)
        else:
            self.fc_ser.write(cmd_frame)

    def poll_sik_downlink(self):
        if not self.sik_ser:
            return []
        data = self.sik_ser.read(512)
        if data:
            self.sik_buf.extend(data)
        frames = []
        while len(self.sik_buf) >= 32:
            if self.sik_buf[0] != 0xAA or self.sik_buf[1] != 0x55:
                del self.sik_buf[0]
                continue
            frame = bytes(self.sik_buf[:32])
            del self.sik_buf[:32]
            if crc16_ccitt(frame[:-2]) == struct.unpack("<H", frame[-2:])[0]:
                self.sik_rx_count += 1
                frames.append(frame)
            else:
                self.sik_drop_count += 1
        return frames

XML = """<mujoco model="sprite_coaxial_45_realistic">
  <compiler angle="degree"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><headlight diffuse="0.65 0.65 0.68" ambient="0.35 0.35 0.38"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.42 0.56 0.72" rgb2="0.68 0.76 0.85" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.32 0.36 0.31" rgb2="0.38 0.42 0.37" width="256" height="256"/>
    <material name="gmat" texture="grid" texrepeat="16 16"/>
    <!-- Uncomment next line after saving your binary STL as shroud.stl -->
    <!-- <mesh name="shroud_cad" file="shroud.stl" scale="0.001 0.001 0.001"/> -->
  </asset>
  <worldbody>
    <light pos="3 -4 12" dir="-0.3 0.4 -1" diffuse="0.75 0.74 0.72"/>
    <geom type="plane" size="16 16 0.1" material="gmat" friction="0.95 0.01 0.01"/>
    <!-- Launch Pad (0,0) & Target Landing Pad (1.4,0) -->
    <geom type="cylinder" pos="0 0 0.004" size="0.42 0.004" rgba="0.25 0.28 0.32 1"/>
    <geom type="cylinder" pos="1.4 0 0.004" size="0.45 0.004" rgba="0.95 0.45 0.1 1"/>
    <geom type="cylinder" pos="1.4 0 0.005" size="0.16 0.0045" contype="0" conaffinity="0" rgba="0.98 0.92 0.82 1"/>
    <!-- World Axis Marker + Live Wind Indicator Mast -->
    <geom type="sphere" pos="-0.5 -0.5 0.01" size="0.025" contype="0" conaffinity="0" rgba="0.95 0.95 0.95 1"/>
    <geom type="capsule" fromto="-0.5 -0.5 0.01 0.1 -0.5 0.01" size="0.012" contype="0" conaffinity="0" rgba="0.95 0.15 0.15 1"/>
    <geom type="capsule" fromto="-0.5 -0.5 0.01 -0.5 0.1 0.01" size="0.012" contype="0" conaffinity="0" rgba="0.15 0.90 0.25 1"/>
    <geom type="capsule" fromto="-0.5 -0.5 0.01 -0.5 -0.5 0.61" size="0.012" contype="0" conaffinity="0" rgba="0.15 0.45 0.98 1"/>
    <geom name="wind_arr" type="box" pos="-0.5 -0.5 0.65" size="0.14 0.014 0.014" contype="0" conaffinity="0" rgba="0.20 0.85 0.95 0.85"/>

    <body name="vtol" pos="0 0 0.28">
      <freejoint/>
      <!-- 118mm ID / 124mm OD Shroud + Coaxial 2207 Motor Pod -->
      <geom type="cylinder" pos="0 0 -0.04" size="0.062 0.076" mass="0.253" contype="0" conaffinity="0" rgba="0.92 0.94 0.96 0.42"/>
      <!-- Uncomment next line to overlay your CAD STL mesh -->
      <!-- <geom type="mesh" mesh="shroud_cad" pos="0 0 -0.11" contype="0" conaffinity="0" rgba="0.85 0.88 0.92 0.55"/> -->
      <geom type="cylinder" pos="0 0 -0.02" size="0.0145 0.025" mass="0.240" contype="0" conaffinity="0" rgba="0.16 0.16 0.19 1"/>

      <!-- Counter-Rotating 4.5-inch Rotor Blades (Visual Spin) -->
      <geom name="r_top" type="box" pos="0 0 0.008" size="0.056 0.007 0.0012" mass="0.001" contype="0" conaffinity="0" rgba="0.12 0.12 0.15 0.88"/>
      <geom name="r_bot" type="box" pos="0 0 -0.048" size="0.056 0.007 0.0012" mass="0.001" contype="0" conaffinity="0" rgba="0.95 0.42 0.10 0.88"/>

      <!-- Side-Saddle Bonka 4S 1000mAh Packs (+X and -X flanking upper shroud) -->
      <geom type="box" pos="0.082 0 0.002" size="0.011 0.017 0.0375" mass="0.120" contype="0" conaffinity="0" rgba="0.12 0.48 0.35 1"/>
      <geom type="box" pos="-0.082 0 0.002" size="0.011 0.017 0.0375" mass="0.120" contype="0" conaffinity="0" rgba="0.12 0.48 0.35 1"/>
      <geom type="box" pos="0.074 0 -0.036" size="0.019 0.018 0.002" mass="0.015" contype="0" conaffinity="0" rgba="0.18 0.36 0.30 1"/>
      <geom type="box" pos="-0.074 0 -0.036" size="0.019 0.018 0.002" mass="0.015" contype="0" conaffinity="0" rgba="0.18 0.36 0.30 1"/>

      <!-- Cross-Bridge for SpeedyBee F405 Wing + Slightly Off-Axis SiK Radio/Antenna Mast (~1.8mm CG offset) -->
      <geom type="box" pos="0 0 0.052" size="0.070 0.018 0.004" mass="0.042" contype="0" conaffinity="0" rgba="0.20 0.22 0.26 1"/>
      <geom type="cylinder" pos="0.032 -0.028 0.078" size="0.006 0.022" mass="0.012" contype="0" conaffinity="0" rgba="0.10 0.10 0.12 1"/>

      <geom name="plume" type="capsule" fromto="0 0 -0.13 0 0 -0.34" size="0.042" mass="0.001" contype="0" conaffinity="0" rgba="1 0.5 0.08 0"/>
      <site name="noz" pos="0 0 -0.095"/><site name="imu" pos="0 0 0.052"/>

      <!-- 3 Flat-Plate Vanes at 0, 120, 240 deg -->
      <body pos="0.035 0 -0.095">
        <joint name="j0" axis="1 0 0" range="-15 15" armature="0.0005" damping="0.003"/>
        <geom type="box" pos="0 0 -0.012" size="0.022 0.0012 0.018" mass="0.008" contype="0" conaffinity="0" rgba="0.05 0.65 0.98 1"/>
      </body>
      <body pos="-0.0175 0.0303 -0.095" euler="0 0 120">
        <joint name="j1" axis="1 0 0" range="-15 15" armature="0.0005" damping="0.003"/>
        <geom type="box" pos="0 0 -0.012" size="0.022 0.0012 0.018" mass="0.008" contype="0" conaffinity="0" rgba="0.05 0.65 0.98 1"/>
      </body>
      <body pos="-0.0175 -0.0303 -0.095" euler="0 0 240">
        <joint name="j2" axis="1 0 0" range="-15 15" armature="0.0005" damping="0.003"/>
        <geom type="box" pos="0 0 -0.012" size="0.022 0.0012 0.018" mass="0.008" contype="0" conaffinity="0" rgba="0.05 0.65 0.98 1"/>
      </body>

      <!-- 4 Landing Legs (Touchdown at local Z = -0.27 m) -->
      <geom type="capsule" fromto="0.044 0.044 -0.09 0.120 0.120 -0.27" size="0.005" mass="0.02125" rgba="0.15 0.15 0.17 1"/><site name="f1" pos="0.120 0.120 -0.27" size="0.015"/>
      <geom type="capsule" fromto="-0.044 0.044 -0.09 -0.120 0.120 -0.27" size="0.005" mass="0.02125" rgba="0.15 0.15 0.17 1"/><site name="f2" pos="-0.120 0.120 -0.27" size="0.015"/>
      <geom type="capsule" fromto="-0.044 -0.044 -0.09 -0.120 -0.120 -0.27" size="0.005" mass="0.02125" rgba="0.15 0.15 0.17 1"/><site name="f3" pos="-0.120 -0.120 -0.27" size="0.015"/>
      <geom type="capsule" fromto="0.044 -0.044 -0.09 0.120 -0.120 -0.27" size="0.005" mass="0.02125" rgba="0.15 0.15 0.17 1"/><site name="f4" pos="0.120 -0.120 -0.27" size="0.015"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="j0" kp="1.8" kv="0.06" forcerange="-0.22 0.22" ctrlrange="-0.2618 0.2618"/>
    <position joint="j1" kp="1.8" kv="0.06" forcerange="-0.22 0.22" ctrlrange="-0.2618 0.2618"/>
    <position joint="j2" kp="1.8" kv="0.06" forcerange="-0.22 0.22" ctrlrange="-0.2618 0.2618"/>
  </actuator>
  <sensor>
    <accelerometer site="imu" noise="0.035"/>
    <gyro site="imu" noise="0.0025"/>
    <touch site="f1"/><touch site="f2"/><touch site="f3"/><touch site="f4"/>
  </sensor>
</mujoco>"""

def rot_mat(r, p, y):
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr]
    ])

def outer_mpc(p, v, p_ref, v_ref, kp=2.0, kv=2.8, lim=2.2):
    return float(np.clip(kp * (p_ref - p) + kv * (v_ref - v), -lim, lim))

parser = argparse.ArgumentParser(description="SPRITE 4.5-in Coaxial VTVL 6-DOF SITL & SpeedyBee F405 Wing HITL")
parser.add_argument("--hitl", type=str, default=None, help="Serial port for SpeedyBee F405 Wing USB VCP")
parser.add_argument("--baud", type=int, default=921600, help="HITL USB serial baud rate (default: 921600)")
parser.add_argument("--sik", type=str, default=None, help="Optional physical 433 MHz SiK ground dongle port")
parser.add_argument("--list-ports", action="store_true", help="List available serial ports and exit")
args = parser.parse_args()

if args.list_ports:
    if list_ports is None:
        print("Install pyserial first: pip install pyserial")
    else:
        for p in list_ports.comports():
            print(f"{p.device} — {p.description}")
    sys.exit(0)

hitl_bridge = HITLSerialBridge(args.hitl, args.baud, args.sik) if args.hitl else None
MODE_STR = f"HITL ({args.hitl})" if hitl_bridge else "SITL (REALISM+)"

lock = threading.Lock()
pending_cmds = collections.deque()
ui_state = {
    "mode": MODE_STR, "t": 0.0, "phase": PHASES[0], "rssi": -49, "lat_ms": 20.0,
    "rx_ok": 0, "rx_drop": 0, "baud_pct": 18.5, "vbat": 16.8,
    "th_pct": 0.0, "armed": False, "att": [0.0, 0.0, 0.0], "pos": [0.0, 0.0, 0.28],
    "vel": [0.0, 0.0, 0.0], "ekf_err_cm": 0.0, "failsafe": False,
    "wind_ms": 0.4, "vib_g": 0.0, "pwm_hz": 250
}

HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>SPRITE 4.5" HITL / 433MHz SiK GCS</title><style>
*{box-sizing:border-box;margin:0;padding:0}body{background:#090c10;color:#e2e8f0;font-family:monospace;padding:10px;font-size:12px}
.hdr{display:flex;justify-content:space-between;align-items:center;background:#131820;border:1px solid #2b3545;padding:10px 14px;border-radius:4px;margin-bottom:8px}
.grid{display:grid;grid-template-columns:280px 1fr;gap:8px}
.card{background:#11161f;border:1px solid #263040;padding:10px;border-radius:4px;margin-bottom:8px}
.ct{font-size:10px;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;border-bottom:1px solid #1e2633;padding-bottom:4px;margin-bottom:8px}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:6px}
button{border:none;padding:10px 6px;font-family:monospace;font-weight:bold;cursor:pointer;border-radius:3px;color:#fff;font-size:11px}
.b-go{background:#16a34a}.b-ab{background:#dc2626}.b-fs{background:#d97706}.b-rs{background:#334155}
.kv{display:grid;grid-template-columns:1fr 1fr;gap:6px 10px;font-size:11px}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:8px}
canvas{width:100%;height:135px;background:#070a0e;border:1px solid #1c2330;display:block}
.badge{padding:3px 8px;border-radius:3px;background:#1e293b;color:#38bdf8;font-weight:bold}
</style></head><body>
<div class="hdr">
  <div><b style="font-size:15px;letter-spacing:1px">SPRITE 4.5" COAXIAL // 433 MHz SiK GCS</b> <span id="md" style="color:#34d399;margin-left:8px">SITL</span></div>
  <div><span class="badge" id="arm">ESC DISARMED</span> <span class="badge" id="ph">PAD IDLE</span> <b id="met" style="margin-left:10px">MET: 0.00s</b></div>
</div>
<div class="grid">
  <div>
    <div class="card">
      <div class="ct">433 MHz Uplink Commands</div>
      <div class="btns">
        <button class="b-go" onclick="sendCmd('launch')">LAUNCH</button>
        <button class="b-ab" onclick="sendCmd('abort')">ABORT</button>
        <button class="b-fs" onclick="sendCmd('drop')">LINK DROP (2.5s)</button>
        <button class="b-rs" onclick="sendCmd('reset')">RESET SIM</button>
      </div>
    </div>
    <div class="card">
      <div class="ct">SiK 433 MHz RF Link Health</div>
      <div class="kv" id="rf"></div>
    </div>
    <div class="card">
      <div class="ct">Navigation, Environment & 4S2P</div>
      <div class="kv" id="nav"></div>
    </div>
  </div>
  <div class="plots">
    <div class="card"><div class="ct">Altitude AGL (m)</div><canvas id="c_alt"></canvas></div>
    <div class="card"><div class="ct">Horizontal Position X/Y (m)</div><canvas id="c_pos"></canvas></div>
    <div class="card"><div class="ct">Attitude Roll / Pitch (deg)</div><canvas id="c_att"></canvas></div>
    <div class="card"><div class="ct">Throttle (%) & Cutoff</div><canvas id="c_thr"></canvas></div>
  </div>
</div>
<script>
const N=120, B={alt:Array(N).fill(0),px:Array(N).fill(0),py:Array(N).fill(0),rl:Array(N).fill(0),pt:Array(N).fill(0),thr:Array(N).fill(0)};
const P=(k,v)=>{B[k].push(v);B[k].shift()};
function sendCmd(c){fetch('/cmd?c='+c)}
function plot(id,S,mn,mx){
  const c=document.getElementById(id);c.width=c.clientWidth;c.height=c.clientHeight;
  const x=c.getContext('2d'),w=c.width,h=c.height;x.clearRect(0,0,w,h);
  S.forEach(([a,col])=>{x.strokeStyle=col;x.lineWidth=1.6;x.beginPath();a.forEach((v,i)=>{const px=i/(N-1)*w,py=h-(Math.max(mn,Math.min(mx,v))-mn)/(mx-mn)*h;i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()});
}
setInterval(async()=>{
  try{
    const d=await(await fetch('/d')).json();
    P('alt',Math.max(0,d.pos[2]-0.27));P('px',d.pos[0]);P('py',d.pos[1]);
    P('rl',d.att[0]);P('pt',d.att[1]);P('thr',d.th_pct);
    document.getElementById('md').textContent=d.mode;
    const armEl=document.getElementById('arm');
    armEl.textContent=d.armed?'ESC ARMED':'ESC CUTOFF (0%)';
    armEl.style.color=d.armed?'#22c55e':'#ef4444';
    document.getElementById('ph').textContent=d.phase;
    document.getElementById('ph').style.color=d.failsafe?'#f59e0b':'#38bdf8';
    document.getElementById('met').textContent='MET: '+d.t.toFixed(2)+'s';
    document.getElementById('rf').innerHTML=`
      <span>RSSI: <b>${d.rssi} dBm</b></span><span>Hop Lag: <b>${d.lat_ms.toFixed(0)} ms</b></span>
      <span>RX OK: <b>${d.rx_ok}</b></span><span>Dropped: <b>${d.rx_drop}</b></span>
      <span>UART Load: <b>${d.baud_pct}%</b></span><span>Servo PWM: <b>${d.pwm_hz} Hz</b></span>`;
    document.getElementById('nav').innerHTML=`
      <span>4S2P LiPo: <b>${d.vbat.toFixed(2)} V</b></span><span>Throttle: <b>${d.th_pct.toFixed(1)}%</b></span>
      <span>Pos X: <b>${d.pos[0].toFixed(2)} m</b></span><span>Pos Y: <b>${d.pos[1].toFixed(2)} m</b></span>
      <span>Alt AGL: <b>${Math.max(0,d.pos[2]-0.27).toFixed(2)} m</b></span><span>EKF Drift: <b>${d.ekf_err_cm.toFixed(1)} cm</b></span>
      <span>Wind: <b>${d.wind_ms.toFixed(2)} m/s</b></span><span>IMU Vib: <b>${d.vib_g.toFixed(2)} g</b></span>`;
    plot('c_alt',[[B.alt,'#38bdf8']],0,2.0);
    plot('c_pos',[[B.px,'#ef4444'],[B.py,'#22c55e']],-0.4,1.7);
    plot('c_att',[[B.rl,'#a855f7'],[B.pt,'#eab308']],-15,15);
    plot('c_thr',[[B.thr,'#34d399']],0,100);
  }catch(e){}
},40);
</script></body></html>"""

class GCSHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/cmd?c="):
            c = self.path.partition("=")[2]
            with lock:
                pending_cmds.append(c)
            self.send_response(200); self.end_headers()
        elif self.path == "/d":
            with lock:
                body = json.dumps(ui_state).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(HTML.encode())
    def log_message(self, *a):
        pass

class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True

threading.Thread(target=lambda: ReusableHTTPServer(("127.0.0.1", 8080), GCSHandler).serve_forever(), daemon=True).start()
webbrowser.open("http://127.0.0.1:8080")

m = mujoco.MjModel.from_xml_string(XML); d = mujoco.MjData(m)
vid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "vtol")
nid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "noz")
pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "plume")
rt_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_top")
rb_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "r_bot")
wa_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wind_arr")

T = [(float(-np.sin(np.deg2rad(a))), float(np.cos(np.deg2rad(a)))) for a in (0, 120, 240)]
vf = lambda a: 0.24 * float(np.sin(2.5 * float(a)))
rng = np.random.default_rng(42)
radio = SiKRadio433(baud=57600, air_kbps=64)

# Realistic build imperfections: tiny vane mechanical zero-trim offsets & digital MG90S backlash
VANE_TRIM_OFFSET = np.deg2rad(np.array([0.40, -0.30, 0.25]))
VANE_BACKLASH = np.deg2rad(0.10)  # +-0.10 deg digital micro-servo deadband

def init_flight_state():
    return {
        "thrust_top": 0.0,
        "thrust_bot": 0.0,
        "true_ba": np.array([0.07, -0.05, 0.10]),
        "true_bg": np.array([0.004, -0.003, 0.002]),
        "bat_mah_used": 0.0,
        "v_pol_sag": 0.0,
        "est_att": np.zeros(3),
        "est_bg": np.zeros(3),
        "x_ekf": np.array([0.0, 0.0, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        "P_ekf": np.diag([0.01, 0.01, 0.01, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]),
        "acc_lpf": BiquadLPF3(fc=75.0, fs=500.0),
        "gyr_lpf": BiquadLPF3(fc=95.0, fs=500.0),
        "int_p": 0.0, "int_r": 0.0, "int_z": 0.0,
        "ax_mpc": 0.0, "ay_mpc": 0.0, "az_mpc": 0.0,
        "v_bat_filt": 16.8,
        "pwm_held": np.zeros(3),
        "wind_gust": np.zeros(3),
        "rotor_ang": 0.0,
        "launch_t": None,
        "last_gcs_rx_t": 0.0,
        "abort_mode": False,
        "rf_failsafe": False,
        "contact_ticks": 0,
        "landed": False,
        "logged": False,
        "tx_seq": 0,
        "ul_seq": 0,
        "hitl_seq": 0,
    }

st = init_flight_state()
Q_ekf = np.diag([1e-6, 1e-6, 1e-6, 6e-4, 6e-4, 6e-4, 1e-6, 1e-6, 1e-6])
R_INT = 0.028  # Parallel 4S2P 2000mAh 35C internal resistance (ohms)
step = 0
last_tof_mm = 120
last_flow_mrads = (0, 0)

with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.type, v.cam.trackbodyid, v.cam.distance, v.cam.azimuth, v.cam.elevation = 1, vid, 1.85, 90, -24
    while v.is_running():
        t0, t = time.time(), float(d.time)
        dt = 0.002

        with lock:
            while pending_cmds:
                c = pending_cmds.popleft()
                if c == "reset":
                    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
                    radio.reset_stats()
                    st = init_flight_state()
                    step = 0
                    t = 0.0
                    if hitl_bridge:
                        st["ul_seq"] = (st["ul_seq"] + 1) & 0xFFFF
                        raw_u = struct.pack(FMT_CMD, b"\xAA\x55", st["ul_seq"], CMD_RESET, 0)
                        hitl_bridge.send_sik_uplink(raw_u + struct.pack("<H", crc16_ccitt(raw_u)))
                elif c == "drop":
                    radio.blackout_until = t + 2.5
                elif c in ("launch", "abort"):
                    code = CMD_LAUNCH if c == "launch" else CMD_ABORT
                    st["ul_seq"] = (st["ul_seq"] + 1) & 0xFFFF
                    raw_u = struct.pack(FMT_CMD, b"\xAA\x55", st["ul_seq"], code, 0)
                    pkt_u = raw_u + struct.pack("<H", crc16_ccitt(raw_u))
                    if hitl_bridge:
                        hitl_bridge.send_sik_uplink(pkt_u)
                    else:
                        radio.send_uplink(t, pkt_u)

        if step % 50 == 0:
            st["ul_seq"] = (st["ul_seq"] + 1) & 0xFFFF
            hb_raw = struct.pack(FMT_CMD, b"\xAA\x55", st["ul_seq"], CMD_HEARTBEAT, 0)
            hb_pkt = hb_raw + struct.pack("<H", crc16_ccitt(hb_raw))
            if hitl_bridge:
                hitl_bridge.send_sik_uplink(hb_pkt)
            else:
                radio.send_uplink(t, hb_pkt)

        # =====================================================================
        # 1. HARDWARE SENSOR, MOTOR HARMONICS & TWO-STAGE 4S2P BATTERY SAG
        # =====================================================================
        pos_true = d.qpos[:3].copy()
        vel_true = d.qvel[:3].copy()
        omega_true = d.qvel[3:6].copy()
        d0 = float(d.qpos[7]) + VANE_TRIM_OFFSET[0]
        d1 = float(d.qpos[8]) + VANE_TRIM_OFFSET[1]
        d2 = float(d.qpos[9]) + VANE_TRIM_OFFSET[2]
        R_true = d.xmat[vid].reshape(3, 3).copy()

        # Coaxial rotor harmonic vibration injected into MEMS IMU (proportional to thrust)
        tot_thrust = st["thrust_top"] + st["thrust_bot"]
        thr_norm = float(np.clip(tot_thrust / MAX_T_NOM, 0.0, 1.0))
        vib_acc = thr_norm * np.array([
            1.45 * np.sin(2.0 * np.pi * 185.0 * t) + 0.65 * np.cos(2.0 * np.pi * 235.0 * t),
            1.35 * np.cos(2.0 * np.pi * 185.0 * t) - 0.60 * np.sin(2.0 * np.pi * 235.0 * t),
            1.80 * np.sin(2.0 * np.pi * 210.0 * t),
        ])
        vib_gyr = thr_norm * np.array([
            0.035 * np.sin(2.0 * np.pi * 185.0 * t),
            0.035 * np.cos(2.0 * np.pi * 185.0 * t),
            0.025 * np.sin(2.0 * np.pi * 235.0 * t),
        ])

        acc_raw = d.sensordata[0:3].copy() + st["true_ba"] + vib_acc
        gyr_raw = d.sensordata[3:6].copy() + st["true_bg"] + vib_gyr
        vib_g_rms = float(np.linalg.norm(vib_acc) / 9.81)

        f1, f2, f3, f4 = d.sensordata[6:10]
        foot_mask = (
            (1 if f1 > 1.0 else 0) |
            (2 if f2 > 1.0 else 0) |
            (4 if f3 > 1.0 else 0) |
            (8 if f4 > 1.0 else 0)
        )

        # Two-stage LiPo voltage model (ohmic drop + RC polarization recovery)
        p_ideal = (max(tot_thrust, 0.0)**1.5) / np.sqrt(2.0 * RHO * A_DUCT)
        p_elec = p_ideal / 0.66 + 12.0
        v_oc = 16.8 - 2.0 * (st["bat_mah_used"] / 2000.0)
        i_bat = p_elec / max(v_oc, 13.0)
        st["v_pol_sag"] += (dt / 0.85) * (0.015 * i_bat - st["v_pol_sag"])
        v_bat_true = v_oc - i_bat * R_INT - st["v_pol_sag"]
        st["bat_mah_used"] += (i_bat * dt) * (1000.0 / 3600.0)
        v_bat_meas = float(v_bat_true + rng.normal(0.0, 0.03))

        # Exteroceptive sensors at 50 Hz (ToF + Optical Flow with <8cm blind-zone flag)
        has_extero = (step % 10 == 0)
        flow_valid = False
        if has_extero:
            tilt_cos_true = max(float(R_true[2, 2]), 0.5)
            h_agl_true = max(float(pos_true[2]) - 0.27, 0.0)
            tof_range_true = (h_agl_true + 0.11) / tilt_cos_true
            tof_meas = tof_range_true + float(rng.normal(0.0, 0.012))
            last_tof_mm = int(np.clip(round(tof_meas * 1000.0), 0, 65535))

            if h_agl_true >= 0.08:
                flow_valid = True
                h_opt = h_agl_true + 0.11
                v_b_true = R_true.T @ vel_true
                flow_meas = np.array([
                    float(v_b_true[0]) / h_opt - float(omega_true[1]) + float(rng.normal(0.0, 0.035)),
                    float(v_b_true[1]) / h_opt + float(omega_true[0]) + float(rng.normal(0.0, 0.035))
                ])
                last_flow_mrads = (
                    int(np.clip(round(flow_meas[0] * 1000.0), -32768, 32767)),
                    int(np.clip(round(flow_meas[1] * 1000.0), -32768, 32767)),
                )
            else:
                flow_meas = np.zeros(2)
                last_flow_mrads = (0, 0)

        # =====================================================================
        # 2. HITL HARDWARE LOOP OR SITL ONBOARD FLIGHT CONTROLLER
        # =====================================================================
        if hitl_bridge:
            st["hitl_seq"] = (st["hitl_seq"] + 1) & 0xFFFF
            sens_raw = struct.pack(
                FMT_HITL_SENS, b"\xAA\x56", st["hitl_seq"], int(t * 1000) & 0xFFFF,
                int(np.clip(round(acc_raw[0] * 1000.0), -32768, 32767)),
                int(np.clip(round(acc_raw[1] * 1000.0), -32768, 32767)),
                int(np.clip(round(acc_raw[2] * 1000.0), -32768, 32767)),
                int(np.clip(round(gyr_raw[0] * 1000.0), -32768, 32767)),
                int(np.clip(round(gyr_raw[1] * 1000.0), -32768, 32767)),
                int(np.clip(round(gyr_raw[2] * 1000.0), -32768, 32767)),
                last_tof_mm, last_flow_mrads[0], last_flow_mrads[1],
                int(np.clip(round(v_bat_meas * 100.0), 0, 65535)),
                foot_mask, (1 if has_extero else 0) | (2 if flow_valid else 0)
            )
            hitl_bridge.send_sensors(sens_raw + struct.pack("<H", crc16_ccitt(sens_raw)))
            _, (t_top_norm, t_bot_norm, v0_cmd, v1_cmd, v2_cmd, ph_id, armed_hitl) = hitl_bridge.poll_actuators()

            if not armed_hitl:
                d.ctrl[:] = [0.0, 0.0, 0.0]
                st["thrust_top"] = st["thrust_bot"] = 0.0
            else:
                if step % 2 == 0:
                    st["pwm_held"] = np.clip([v0_cmd, v1_cmd, v2_cmd], -MAX_VANE_RAD, MAX_VANE_RAD)
                err_b = st["pwm_held"] - d.ctrl
                dead_err = np.where(np.abs(err_b) > VANE_BACKLASH, err_b - np.sign(err_b)*VANE_BACKLASH, 0.0)
                d.ctrl[:] = np.clip(d.ctrl + np.clip(dead_err, -6.5*dt, 6.5*dt), -MAX_VANE_RAD, MAX_VANE_RAD)

                max_t_est = MAX_T_NOM * (v_bat_meas / 14.8)**1.8
                cmd_top = 0.5 * max_t_est * t_top_norm
                cmd_bot = 0.5 * max_t_est * t_bot_norm
                st["thrust_top"] += (dt / (TAU_UP if cmd_top >= st["thrust_top"] else TAU_DN)) * (cmd_top - st["thrust_top"])
                st["thrust_bot"] += (dt / (TAU_UP if cmd_bot >= st["thrust_bot"] else TAU_DN)) * (cmd_bot - st["thrust_bot"])

            armed = armed_hitl
            landing = False
            ft = t
            est_x, est_y, est_z = float(pos_true[0]), float(pos_true[1]), float(pos_true[2])
            est_vx, est_vy, est_vz = float(vel_true[0]), float(vel_true[1]), float(vel_true[2])
            est_roll = float(np.arctan2(R_true[2, 1], R_true[2, 2]))
            est_pitch = float(np.arcsin(np.clip(-R_true[2, 0], -1.0, 1.0)))
            est_yaw = float(np.arctan2(R_true[1, 0], R_true[0, 0]))
        else:
            for u_frame in radio.poll_uplink(t):
                _, _, u_cmd, _ = struct.unpack(FMT_CMD, u_frame[:-2])
                st["last_gcs_rx_t"] = t
                if u_cmd == CMD_LAUNCH and st["launch_t"] is None and not st["landed"]:
                    st["launch_t"] = t
                elif u_cmd == CMD_ABORT and st["launch_t"] is not None:
                    st["abort_mode"] = True

            # Biquad IMU Filtering (75 Hz Accel / 95 Hz Gyro)
            acc_meas = st["acc_lpf"].step(acc_raw)
            gyr_meas = st["gyr_lpf"].step(gyr_raw)
            rate_b = gyr_meas - st["est_bg"]

            st["v_bat_filt"] += 0.05 * (v_bat_meas - st["v_bat_filt"])

            R_est = rot_mat(*st["est_att"])
            fb_lat_est = np.array([
                -tot_thrust * sum(vf(dj) * tx for dj, (tx, _) in zip(d.ctrl, T)),
                -tot_thrust * sum(vf(dj) * ty for dj, (_, ty) in zip(d.ctrl, T)),
                0.0
            ]) / MASS
            acc_grav_b = acc_meas - fb_lat_est
            acc_norm = float(np.linalg.norm(acc_grav_b))
            err_att = np.zeros(3)
            if 7.5 < acc_norm < 13.0:
                err_att = np.cross(acc_grav_b / acc_norm, R_est.T @ np.array([0.0, 0.0, 1.0]))
                st["est_bg"] += -0.08 * err_att * dt

            omega_corr = rate_b + 1.8 * err_att
            r_e, p_e, y_e = st["est_att"]
            st["est_att"][0] += (omega_corr[0] + np.sin(r_e)*np.tan(p_e)*omega_corr[1] + np.cos(r_e)*np.tan(p_e)*omega_corr[2]) * dt
            st["est_att"][1] += (np.cos(r_e)*omega_corr[1] - np.sin(r_e)*omega_corr[2]) * dt
            st["est_att"][2] += (np.sin(r_e)/np.cos(p_e)*omega_corr[1] + np.cos(r_e)/np.cos(p_e)*omega_corr[2]) * dt
            R_est = rot_mat(*st["est_att"])

            x_ekf, P_ekf = st["x_ekf"], st["P_ekf"]
            a_w_est = R_est @ (acc_meas - x_ekf[6:9]) + np.array([0.0, 0.0, -9.81])
            x_ekf[0:3] += x_ekf[3:6] * dt + 0.5 * a_w_est * dt**2
            x_ekf[3:6] += a_w_est * dt
            F = np.eye(9)
            F[0:3, 3:6] = np.eye(3) * dt
            F[3:6, 6:9] = -R_est * dt
            P_ekf[:] = F @ P_ekf @ F.T + Q_ekf

            armed = (st["launch_t"] is not None) and (not st["landed"])
            ft = (t - st["launch_t"]) if armed else 0.0

            if armed and (t - st["last_gcs_rx_t"]) > 1.5:
                st["rf_failsafe"] = True

            landing = armed and (ft >= 4.6 or st["abort_mode"] or st["rf_failsafe"])

            if not armed and not st["landed"]:
                H_zupt = np.zeros((6, 9)); H_zupt[0:3, 0:3] = np.eye(3); H_zupt[3:6, 3:6] = np.eye(3)
                y_zupt = np.concatenate([[0.0, 0.0, 0.28], np.zeros(3)]) - x_ekf[0:6]
                K = P_ekf @ H_zupt.T @ np.linalg.inv(H_zupt @ P_ekf @ H_zupt.T + np.eye(6)*1e-4)
                x_ekf[:] += K @ y_zupt
                P_ekf[:] = (np.eye(9) - K @ H_zupt) @ P_ekf

            if has_extero:
                tilt_cos_est = max(float(R_est[2, 2]), 0.5)
                z_tof_est = tof_meas * tilt_cos_est + 0.16
                H_tof = np.zeros((1, 9)); H_tof[0, 2] = 1.0
                K_t = P_ekf @ H_tof.T / (H_tof @ P_ekf @ H_tof.T + 0.015**2)[0, 0]
                x_ekf[:] += K_t[:, 0] * (z_tof_est - x_ekf[2])
                P_ekf[:] = (np.eye(9) - K_t @ H_tof) @ P_ekf

                if flow_valid:
                    h_est = max(float(x_ekf[2]) - 0.16, 0.08)
                    v_b_est = R_est.T @ x_ekf[3:6]
                    y_flow_pred = np.array([
                        float(v_b_est[0]) / h_est - float(rate_b[1]),
                        float(v_b_est[1]) / h_est + float(rate_b[0])
                    ])
                    H_flow = np.zeros((2, 9))
                    H_flow[0:2, 3:6] = R_est.T[0:2, :] / h_est
                    H_flow[0:2, 2] = -v_b_est[0:2] / (h_est**2)
                    K_f = P_ekf @ H_flow.T @ np.linalg.inv(H_flow @ P_ekf @ H_flow.T + np.eye(2)*0.048**2)
                    x_ekf[:] += K_f @ (flow_meas - y_flow_pred)
                    P_ekf[:] = (np.eye(9) - K_f @ H_flow) @ P_ekf

            est_x, est_y, est_z = float(x_ekf[0]), float(x_ekf[1]), float(x_ekf[2])
            est_vx, est_vy, est_vz = float(x_ekf[3]), float(x_ekf[4]), float(x_ekf[5])
            est_roll, est_pitch, est_yaw = float(st["est_att"][0]), float(st["est_att"][1]), float(st["est_att"][2])

            # Latched Touchdown ESC Cutoff (50 ms sustained foot contact > 1.5 N)
            max_f = max(float(f1), float(f2), float(f3), float(f4))
            if landing and not st["landed"] and est_z < 0.315 and abs(est_vz) < 0.55 and max_f > 1.5:
                st["contact_ticks"] += 1
                if st["contact_ticks"] >= 25:
                    st["landed"] = True
                    st["thrust_top"] = st["thrust_bot"] = 0.0
                    st["int_p"] = st["int_r"] = st["int_z"] = 0.0
                    st["pwm_held"][:] = 0.0
                    d.ctrl[:] = [0.0, 0.0, 0.0]
            else:
                st["contact_ticks"] = 0

            if not armed or st["landed"]:
                d.ctrl[:] = [0.0, 0.0, 0.0]
                st["thrust_top"] = st["thrust_bot"] = 0.0
            else:
                if step % 10 == 0:
                    hold_here = st["abort_mode"] or st["rf_failsafe"]
                    tx_ref = est_x if hold_here else (1.4 if ft >= 1.6 else 0.0)
                    ty_ref = est_y if hold_here else 0.0
                    tz_ref = 0.10 if landing else 1.80
                    vz_ref = (-0.25 if est_z < 0.55 else -0.55) if landing else 0.0
                    st["ax_mpc"] = outer_mpc(est_x, est_vx, tx_ref, 0.0,    kp=2.0, kv=2.8, lim=2.2)
                    st["ay_mpc"] = outer_mpc(est_y, est_vy, ty_ref, 0.0,    kp=2.0, kv=2.8, lim=2.2)
                    st["az_mpc"] = outer_mpc(est_z, est_vz, tz_ref, vz_ref, kp=2.4, kv=3.8, lim=1.8)

                dp = float(np.clip(np.arctan2( st["ax_mpc"], 9.81 + st["az_mpc"]), -0.22, 0.22))
                dr = float(np.clip(np.arctan2(-st["ay_mpc"], 9.81 + st["az_mpc"]), -0.22, 0.22))
                st["int_p"] = float(np.clip(st["int_p"] + (dp - est_pitch)*dt, -0.09, 0.09))
                st["int_r"] = float(np.clip(st["int_r"] + (dr - est_roll )*dt, -0.09, 0.09))

                # High-damping inner PID tuned for side-saddle CG lever arm (~93mm)
                up =  1.65*(dp - est_pitch) + 0.35*st["int_p"] - 0.38*float(rate_b[1])
                ur = -1.65*(dr - est_roll ) - 0.35*st["int_r"] + 0.38*float(rate_b[0])
                uy_diff_t = -1.35*est_yaw - 0.35*float(rate_b[2])

                sc = float(np.clip((est_z - 0.27)/0.14, 0.15, 1.0)) if landing else 1.0
                tgt = np.clip([sc*(tx*up + ty*ur) for tx, ty in T], -MAX_VANE_RAD, MAX_VANE_RAD)

                # 250 Hz Digital Micro-Servo PWM Sample-and-Hold + Small Gearbox Deadband
                if step % 2 == 0:
                    st["pwm_held"] = tgt.copy()
                err_b = st["pwm_held"] - d.ctrl
                dead_err = np.where(np.abs(err_b) > VANE_BACKLASH, err_b - np.sign(err_b)*VANE_BACKLASH, 0.0)
                d.ctrl[:] = np.clip(d.ctrl + np.clip(dead_err, -6.5*dt, 6.5*dt), -MAX_VANE_RAD, MAX_VANE_RAD)

                z_err = (0.10 if landing else 1.80) - est_z
                if abs(z_err) < 0.25 and not landing:
                    st["int_z"] = float(np.clip(st["int_z"] + z_err*dt, -0.8, 0.8))
                fz_req = MASS * (9.81 + st["az_mpc"] + 0.9*st["int_z"]) / max(float(np.cos(est_pitch)*np.cos(est_roll)), 0.85)

                # Compensate for 6% lower-rotor coaxial slipstream loss in thrust allocation
                max_t_est = 0.94 * MAX_T_NOM * (st["v_bat_filt"] / 14.8)**1.8
                thr_tot_cmd = float(np.clip(fz_req / 0.94, MIN_T, max_t_est * 0.96))
                diff_cmd = float(np.clip(uy_diff_t, -1.2, 1.2))
                cmd_top = max(0.5 * MIN_T, 0.5 * thr_tot_cmd + diff_cmd)
                cmd_bot = max(0.5 * MIN_T, 0.5 * thr_tot_cmd - diff_cmd)

                st["thrust_top"] += (dt / (TAU_UP if cmd_top >= st["thrust_top"] else TAU_DN)) * (cmd_top - st["thrust_top"])
                st["thrust_bot"] += (dt / (TAU_UP if cmd_bot >= st["thrust_bot"] else TAU_DN)) * (cmd_bot - st["thrust_bot"])

            ph_id = (
                6 if st["landed"] else
                5 if st["rf_failsafe"] else
                4 if st["abort_mode"] else
                3 if landing else
                2 if (armed and ft >= 1.6) else
                1 if armed else 0
            )

        # =====================================================================
        # 3. RIGID-BODY, COAXIAL SLIPSTREAM, GROUND EFFECT & DRYDEN WIND
        # =====================================================================
        h_agl_phys = max(float(pos_true[2]) - 0.27, 0.0)
        if st["landed"] or (not armed):
            eff_t = 0.0
            yaw_diff_torque = 0.0
            m.geom_rgba[pid, 3] = 0.0
        else:
            max_t_true = MAX_T_NOM * (v_bat_true / 14.8)**1.8
            t_top_c = min(st["thrust_top"], 0.5 * max_t_true)
            t_bot_c = 0.88 * min(st["thrust_bot"], 0.5 * max_t_true)
            thrust_capped = t_top_c + t_bot_c
            ge_factor = max(1.0 - (RAD / (4.0 * max(h_agl_phys + 0.11, 0.09)))**2, 0.85)
            recirc_buffet = (0.12 * np.sin(2.0 * np.pi * 11.0 * t)) if h_agl_phys < 0.25 else 0.0
            eff_t = thrust_capped / ge_factor + recirc_buffet
            yaw_diff_torque = 0.032 * (t_top_c - t_bot_c)
            m.geom_rgba[pid, 3] = 0.42 * (eff_t / MAX_T_NOM)

            st["rotor_ang"] += (140.0 + 380.0 * thr_norm) * dt
            m.geom_quat[rt_id] = [np.cos(0.5*st["rotor_ang"]), 0.0, 0.0, np.sin(0.5*st["rotor_ang"])]
            m.geom_quat[rb_id] = [np.cos(-0.5*st["rotor_ang"]), 0.0, 0.0, np.sin(-0.5*st["rotor_ang"])]

        vane_loss = max(0.88, 1.0 - 0.25 * sum(vf(dj)**2 for dj in (d0, d1, d2)))
        fb = np.array([
            -eff_t * sum(vf(dj)*tx for dj, (tx, _) in zip((d0, d1, d2), T)),
            -eff_t * sum(vf(dj)*ty for dj, (_, ty) in zip((d0, d1, d2), T)),
            eff_t * vane_loss
        ])
        fw = R_true @ fb
        tw = R_true @ np.array([0.0, 0.0, yaw_diff_torque + eff_t * 0.012 * (d0 + d1 + d2) / 3.0])

        # Continuous Dryden-like outdoor turbulence + 1.8 m/s gust front during divert
        st["wind_gust"] += (dt / 0.45) * (rng.normal(0.0, 0.45, 3) - st["wind_gust"])
        gust_front = np.array([-0.3, 1.8, 0.0]) if (armed and 2.1 <= ft <= 3.9 and not st["landed"]) else np.zeros(3)
        v_wind_w = np.array([0.20, 0.25, 0.0]) + st["wind_gust"] + gust_front
        wind_speed_ms = float(np.linalg.norm(v_wind_w[:2]))

        w_ang = float(np.arctan2(v_wind_w[1], v_wind_w[0]))
        m.geom_quat[wa_id] = [np.cos(0.5*w_ang), 0.0, 0.0, np.sin(0.5*w_ang)]
        g_ratio = float(np.clip((wind_speed_ms - 0.4) / 2.0, 0.0, 1.0))
        m.geom_rgba[wa_id] = [0.20 + 0.78*g_ratio, 0.85 - 0.55*g_ratio, 0.95 - 0.80*g_ratio, 0.9]

        v_rel_w = v_wind_w - vel_true
        v_rel_b = R_true.T @ v_rel_w
        fa_body = 0.5 * RHO * 1.08 * 0.044 * float(np.linalg.norm(v_rel_w)) * v_rel_w

        m_dot = float(np.sqrt(0.5 * RHO * A_DUCT * max(fb[2], 0.0)))
        f_ram_w = R_true @ np.array([1.15 * m_dot * v_rel_b[0], 1.15 * m_dot * v_rel_b[1], 0.0])
        r_lip_w = (d.xpos[vid] + R_true @ np.array([0.0, 0.0, 0.04])) - d.xipos[vid]

        d.xfrc_applied[vid, :3] = fw + fa_body + f_ram_w
        d.xfrc_applied[vid, 3:] = tw + np.cross(d.site_xpos[nid] - d.xipos[vid], fw) + np.cross(r_lip_w, f_ram_w)
        mujoco.mj_step(m, d); step += 1

        # Telemetry Update
        if hitl_bridge and args.sik:
            for dl_frame in hitl_bridge.poll_sik_downlink():
                _, seq, t_ms, ph_id_rx, rssi_rx, vbat_cv, thr_pct, r_cd, p_cd, y_cd, x_cm, y_cm, z_cm, vx_cms, vy_cms, vz_cms, flags = struct.unpack(FMT_TLM, dl_frame[:-2])
                with lock:
                    ui_state.update({
                        "t": round(t_ms / 1000.0, 2), "phase": PHASES[min(ph_id_rx, len(PHASES)-1)],
                        "rssi": rssi_rx, "lat_ms": 22.0,
                        "rx_ok": hitl_bridge.sik_rx_count, "rx_drop": hitl_bridge.sik_drop_count,
                        "vbat": vbat_cv / 100.0, "th_pct": float(thr_pct), "armed": bool(thr_pct > 0),
                        "att": [r_cd / 100.0, p_cd / 100.0, y_cd / 100.0],
                        "pos": [x_cm / 100.0, y_cm / 100.0, z_cm / 100.0],
                        "vel": [vx_cms / 100.0, vy_cms / 100.0, vz_cms / 100.0],
                        "failsafe": bool(flags & 1), "wind_ms": wind_speed_ms, "vib_g": vib_g_rms,
                    })
        elif step % 15 == 0:
            st["tx_seq"] = (st["tx_seq"] + 1) & 0xFFFF
            dist_to_gcs = float(np.linalg.norm(pos_true - np.array([-1.5, -1.5, 1.0])))
            thr_pct_val = 0 if (st["landed"] or not armed) else int(np.clip(round(eff_t / MAX_T_NOM * 100), 0, 100))
            raw_pkt = struct.pack(
                FMT_TLM, b"\xAA\x55", st["tx_seq"], int((ft if armed else t) * 1000) & 0xFFFF,
                ph_id, radio._rssi_at_dist(dist_to_gcs), int(round(v_bat_meas * 100)), thr_pct_val,
                int(round(np.rad2deg(est_roll) * 100)),
                int(round(np.rad2deg(est_pitch) * 100)),
                int(round(np.rad2deg(est_yaw) * 100)),
                int(round(est_x * 100)), int(round(est_y * 100)), int(round(est_z * 100)),
                int(round(est_vx * 100)), int(round(est_vy * 100)), int(round(est_vz * 100)),
                1 if st["rf_failsafe"] else 0
            )
            radio.send_downlink(t, raw_pkt + struct.pack("<H", crc16_ccitt(raw_pkt)), dist_to_gcs)

            for dl_frame, rssi, lat_ms in radio.poll_downlink(t):
                _, seq, t_ms, ph_id_rx, _, vbat_cv, thr_pct, r_cd, p_cd, y_cd, x_cm, y_cm, z_cm, vx_cms, vy_cms, vz_cms, flags = struct.unpack(FMT_TLM, dl_frame[:-2])
                ekf_err = float(np.hypot((x_cm/100.0) - float(pos_true[0]), (y_cm/100.0) - float(pos_true[1]))) * 100.0
                baud_pct = round((32 * 33.33) / (radio.baud / 10.0) * 100.0, 1)
                with lock:
                    ui_state.update({
                        "t": round(t_ms / 1000.0, 2), "phase": PHASES[ph_id_rx],
                        "rssi": rssi, "lat_ms": lat_ms,
                        "rx_ok": radio.rx_packets, "rx_drop": radio.drop_packets,
                        "baud_pct": baud_pct, "vbat": vbat_cv / 100.0,
                        "th_pct": float(thr_pct), "armed": bool(thr_pct > 0),
                        "att": [r_cd / 100.0, p_cd / 100.0, y_cd / 100.0],
                        "pos": [x_cm / 100.0, y_cm / 100.0, z_cm / 100.0],
                        "vel": [vx_cms / 100.0, vy_cms / 100.0, vz_cms / 100.0],
                        "ekf_err_cm": ekf_err, "failsafe": bool(flags & 1),
                        "wind_ms": wind_speed_ms, "vib_g": vib_g_rms,
                    })

        if st["landed"] and not st["logged"]:
            true_err = float(np.hypot(float(pos_true[0]) - 1.4, float(pos_true[1]))) * 100.0
            print(f"Touchdown & ESC Cutoff MET={ft:.2f}s | True Pad Err: {true_err:.1f} cm | Throttle: 0.0% | Vbat: {v_bat_true:.2f}V")
            st["logged"] = True

        v.sync()
        if (dt_sleep := 0.002 - (time.time() - t0)) > 0:
            time.sleep(dt_sleep)
