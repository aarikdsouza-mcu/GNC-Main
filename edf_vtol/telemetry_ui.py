import socket, json, threading, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer

pkt = {"t":0.0,"phase":"Ground Idle State","bat_v":25.2,"th_pct":0.0,"acc":[0.0,0.0,9.81],"gyr":[0.0,0.0,0.0],"att":[0.0,0.0,0.0],"pos":[0.0,0.0,0.28],"vel":[0.0,0.0,0.0],"vanes":[0.0,0.0,0.0]}

def udp_loop():
    global pkt
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 9870))
    while True:
        data, _ = s.recvfrom(4096)
        pkt = json.loads(data.decode())

HTML = """<!DOCTYPE html><html><head><title>SPRITE Telemetry</title><style>
*{box-sizing:border-box;margin:0;padding:0}body{background:#090b0e;color:#e2e8f0;font-family:monospace;padding:6px;font-size:11px}
.top{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;height:125px;margin-bottom:5px}
.main{display:grid;grid-template-columns:230px 1fr 230px;gap:5px;height:calc(100vh - 142px)}
.col{display:flex;flex-direction:column;gap:5px}.box{background:#111419;border:1px solid #2b313c;padding:5px;display:flex;flex-direction:column}
.t{font-size:10px;color:#94a3b8;text-align:center;border-bottom:1px solid #222730;margin-bottom:3px;font-weight:bold}
canvas{width:100%;flex:1;background:#07090c;display:block}.kv{display:grid;grid-template-columns:1fr 1fr;gap:2px 6px;font-size:10px}
.hdr{background:#1c212b;border:1px solid #384152;padding:6px;text-align:center;font-weight:bold;font-size:12px}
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
    <div class="box"><div class="kv" id="st"></div></div>
    <div class="box" style="flex:1"><div class="t">Altitude (m)</div><canvas id="alt"></canvas></div>
    <div class="box" style="flex:1"><div class="t">XY Pos (m)</div><canvas id="pos"></canvas></div>
    <div class="box" style="flex:1"><div class="t">XY Vel (m/s)</div><canvas id="vel"></canvas></div>
  </div>
  <div class="box" style="position:relative"><div class="t">TVC & ATTITUDE VECTOR SCOPE</div><canvas id="scp"></canvas></div>
  <div class="col">
    <div class="box" style="text-align:center;padding:8px"><b style="font-size:20px;letter-spacing:2px">SPRITE</b><span style="color:#94a3b8">COAXIAL 6-DOF</span><b id="met">MET: 00:00.00</b></div>
    <div class="box"><div class="t">TVC Vanes (120°)</div><div class="kv" id="tvc"></div></div>
    <div class="box" style="height:110px"><div class="t">Throttle (%)</div><canvas id="thr"></canvas></div>
    <div class="box" style="flex:1"><div class="t">Raw Telemetry</div><div class="kv" id="raw"></div></div>
  </div>
</div>
<script>
const N=100, B={gx:Array(N).fill(0),gy:Array(N).fill(0),gz:Array(N).fill(0),ax:Array(N).fill(0),ay:Array(N).fill(0),az:Array(N).fill(9.8),ox:Array(N).fill(0),oy:Array(N).fill(0),oz:Array(N).fill(0),alt:Array(N).fill(0),px:Array(N).fill(0),py:Array(N).fill(0),vx:Array(N).fill(0),vy:Array(N).fill(0),thr:Array(N).fill(0)};
const P=(k,v)=>{B[k].push(v);B[k].shift()};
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
    document.getElementById('st').innerHTML=`<span>Batt:${d.bat_v}V</span><span>Rate:33Hz</span><span>Mass:1.35kg</span><span>Sig:-33dBm</span>`;
    document.getElementById('tvc').innerHTML=`<span>V0:${v0}°</span><span>V1:${v1}°</span><span>V2:${v2}°</span><span style="color:#34d399">MPC+PID</span>`;
    document.getElementById('raw').innerHTML=[['gx',gx],['ax',ax],['gy',gy],['ay',ay],['gz',gz],['az',az],['px',px],['vx',vx],['py',py],['vy',vy],['pz',pz],['vz',vz]].map(([k,v])=>`<span>${k}: <b>${v}</b></span>`).join('');
    plot('gyr',[[B.gx,'#ef4444'],[B.gy,'#22c55e'],[B.gz,'#38bdf8']],-40,40);plot('acc',[[B.ax,'#ef4444'],[B.ay,'#22c55e'],[B.az,'#38bdf8']],-5,22);
    plot('ox',[[B.ox,'#eab308']],-12,12);plot('oy',[[B.oy,'#eab308']],-12,12);plot('oz',[[B.oz,'#eab308']],-12,12);
    plot('alt',[[B.alt,'#38bdf8']],0,2);plot('pos',[[B.px,'#ef4444'],[B.py,'#22c55e']],-0.5,1.8);plot('vel',[[B.vx,'#ef4444'],[B.vy,'#22c55e']],-1.5,1.5);plot('thr',[[B.thr,'#34d399']],0,100);
    const sc=document.getElementById('scp');sc.width=sc.clientWidth;sc.height=sc.clientHeight;const ctx=sc.getContext('2d'),cx=sc.width/2,cy=sc.height/2,R=Math.min(cx,cy)*0.7;
    ctx.strokeStyle='#2b313c';[0.5,1].forEach(r=>{ctx.beginPath();ctx.arc(cx,cy,R*r,0,6.28);ctx.stroke()});
    ctx.fillStyle='#fb923c';ctx.beginPath();ctx.arc(cx+pt/15*R,cy+rl/15*R,7,0,6.28);ctx.fill();
  }catch(e){}
},30);
</script></body></html>"""

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200);self.send_header("Content-Type","application/json" if self.path=="/d" else "text/html");self.end_headers()
        self.wfile.write((json.dumps(pkt) if self.path=="/d" else HTML).encode())
    def log_message(self,*a):pass

threading.Thread(target=udp_loop,daemon=True).start()
webbrowser.open("http://127.0.0.1:8080")
HTTPServer(("127.0.0.1",8080),H).serve_forever()
