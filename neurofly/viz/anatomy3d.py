"""Interactive 3D anatomy and activity viewer (self-contained HTML, no dependencies).

Neurons are drawn at their FlyWire soma positions (anchor point when the soma
is not annotated), coloured by population; spikes from a simulation light the
neurons up during playback.  Drag to rotate, scroll or pinch to zoom.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .style import POPULATION_COLORS

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--plane:#f9f9f9}
@media (prefers-color-scheme: dark){:root{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--plane:#0b0b0b}}
html,body{margin:0;background:var(--plane);color:var(--ink);font-family:system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1100px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:4px 0 2px}
.sub{color:var(--ink2);font-size:13px;margin-bottom:10px;line-height:1.4}
.card{background:var(--surface);border-radius:12px;border:1px solid rgba(127,127,127,.18);overflow:hidden}
canvas{display:block;width:100%;height:min(62vh,560px);touch-action:none;cursor:grab;background:var(--surface)}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 12px;border-top:1px solid var(--grid);font-size:13px}
button{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid rgba(127,127,127,.35);background:var(--surface);color:var(--ink);cursor:pointer}
input[type=range]{flex:1;min-width:140px}
.chip{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;border:1px solid rgba(127,127,127,.3);cursor:pointer;user-select:none}
.chip.off{opacity:.4}
.dot{width:10px;height:10px;border-radius:50%}
.mono{font-variant-numeric:tabular-nums;color:var(--ink2);min-width:150px}
.note{color:var(--ink2);font-size:12px;padding:8px 12px 12px;line-height:1.45}
</style></head><body><div class="wrap">
<h1>__TITLE__</h1><div class="sub">__SUBTITLE__</div>
<div class="card"><canvas id="c"></canvas>
<div class="bar"><button id="play">Play</button><input id="t" type="range" min="0" max="1" value="0" step="1">
<span class="mono" id="clock"></span><button id="reset">Reset view</button></div>
<div class="bar" id="legend"></div>
<div class="note">__NOTE__</div></div></div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const N = D.x.length, nb = D.n_bins;
let yaw = 0.6, pitch = -0.25, zoom = 1.0, playing = false, bin = 0, last = 0;
const on = D.pops.map(() => true);
const spikesByBin = Array.from({length: nb}, () => []);
for (let k = 0; k < D.sb.length; k++) spikesByBin[D.sb[k]].push(D.sn[k]);
const glow = new Float32Array(N);
// centre on the median and scale to the 95th-percentile radius (a few far-away somata may leave the frame)
const med = a => { const s = Float64Array.from(a).sort(); return s[Math.floor(s.length/2)]; };
const cx = med(D.x), cy = med(D.y), cz = med(D.z);
const dist = Float64Array.from({length: N}, (_, i) => Math.hypot(D.x[i]-cx, D.y[i]-cy, D.z[i]-cz)).sort();
const R = dist[Math.floor(0.95*(N-1))];
const slider = document.getElementById('t'); slider.max = nb - 1;
function resize(){const r = cv.getBoundingClientRect(); cv.width = r.width*devicePixelRatio; cv.height = r.height*devicePixelRatio;}
window.addEventListener('resize', ()=>{resize(); draw();}); resize();
function draw(){
  const w = cv.width, h = cv.height, s = Math.min(w,h)/(2.2*R)*zoom;
  const cyw = Math.cos(yaw), syw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  ctx.clearRect(0,0,w,h);
  const order = [];
  const px = new Float32Array(N), py = new Float32Array(N), pz = new Float32Array(N);
  for(let i=0;i<N;i++){
    const x=D.x[i]-cx, y=-(D.y[i]-cy), z=D.z[i]-cz;
    const x1 = cyw*x + syw*z, z1 = -syw*x + cyw*z;
    const y2 = cp*y - sp*z1, z2 = sp*y + cp*z1;
    px[i] = w/2 + x1*s; py[i] = h/2 - y2*s; pz[i] = z2; order.push(i);
  }
  order.sort((a,b)=>pz[a]-pz[b]);
  const dpr = devicePixelRatio;
  for(const i of order){
    const p = D.p[i]; if(!on[p]) continue;
    const g = glow[i];
    ctx.globalAlpha = 0.18 + 0.82*g;
    ctx.fillStyle = D.colors[p];
    const r = (D.size[p] + 3.5*g)*dpr;
    ctx.beginPath(); ctx.arc(px[i], py[i], r, 0, 6.2832); ctx.fill();
  }
  ctx.globalAlpha = 1;
}
function stepTo(b){
  bin = b; slider.value = b;
  for(let i=0;i<N;i++) glow[i] *= 0.6;
  for(const i of spikesByBin[b]) glow[i] = 1;
  const t = (b*D.bin_ms).toFixed(0);
  document.getElementById('clock').textContent = `t = ${t} ms · ${spikesByBin[b].length} spikes` + (D.events[b] ? ` · ${D.events[b]}` : '');
  draw();
}
function loop(ts){ if(playing && ts - last > 60){ last = ts; stepTo((bin+1)%nb); } requestAnimationFrame(loop); }
requestAnimationFrame(loop);
document.getElementById('play').onclick = e => { playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; };
slider.oninput = e => { glow.fill(0); stepTo(+e.target.value); };
document.getElementById('reset').onclick = () => { yaw=0.6; pitch=-0.25; zoom=1; draw(); };
let drag=null; const pts=new Map();
cv.addEventListener('pointerdown', e=>{cv.setPointerCapture(e.pointerId); pts.set(e.pointerId,[e.clientX,e.clientY]); drag=[e.clientX,e.clientY,yaw,pitch];});
cv.addEventListener('pointermove', e=>{
  if(!pts.has(e.pointerId)) return;
  const prev = pts.get(e.pointerId); pts.set(e.pointerId,[e.clientX,e.clientY]);
  if(pts.size===2){ const [a,b]=[...pts.values()]; const d1=Math.hypot(a[0]-b[0],a[1]-b[1]);
    const other=[...pts.entries()].find(([k])=>k!==e.pointerId)[1]; const d0=Math.hypot(prev[0]-other[0],prev[1]-other[1]);
    if(d0>0) zoom=Math.min(6,Math.max(0.4,zoom*d1/d0)); draw(); return; }
  if(drag){ yaw = drag[2] + (e.clientX-drag[0])*0.01; pitch = Math.max(-1.5,Math.min(1.5, drag[3] + (e.clientY-drag[1])*0.01)); draw(); }});
const up = e=>{pts.delete(e.pointerId); if(pts.size===0) drag=null;};
cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
cv.addEventListener('wheel', e=>{e.preventDefault(); zoom=Math.min(6,Math.max(0.4,zoom*Math.exp(-e.deltaY*0.001))); draw();},{passive:false});
const lg = document.getElementById('legend');
D.pops.forEach((name,k)=>{ const c=document.createElement('span'); c.className='chip';
  c.innerHTML=`<span class="dot" style="background:${D.colors[k]}"></span>${name} (${D.counts[k].toLocaleString()})`;
  c.onclick=()=>{on[k]=!on[k]; c.classList.toggle('off',!on[k]); draw();}; lg.appendChild(c);});
stepTo(0);
</script></body></html>"""


def build_viewer(neurons: pd.DataFrame, spikes: dict, duration_ms: float, out_path: str | Path, bin_ms: float = 5.0,
                 title: str = "NEUROFLY", subtitle: str = "", note: str = "", events: dict | None = None,
                 populations=("PN", "KC", "APL", "MBON", "DAN")) -> Path:
    """Write the viewer.

    neurons: table with columns population, soma_*_um / pos_*_um (FlyWire subset).
    spikes: {population: (times_ms, indices into that population's rows in ``neurons``)}.
    events: {bin_index: label} annotations shown in the clock line.
    """
    rows, pop_ix, offsets = [], [], {}
    for k, p in enumerate(populations):
        sub = neurons[neurons.population == p]
        offsets[p] = sum(len(r) for r in rows)
        rows.append(sub)
        pop_ix += [k] * len(sub)
    tab = pd.concat(rows).reset_index(drop=True)
    xyz = np.stack([tab[f"soma_{a}_um"].fillna(tab[f"pos_{a}_um"]).values for a in "xyz"], 1)
    n_bins = int(np.ceil(duration_ms / bin_ms))
    sb, sn = [], []
    for p, (t, i) in spikes.items():
        if p not in offsets:
            continue
        sb.append(np.minimum((np.asarray(t) / bin_ms).astype(int), n_bins - 1))
        sn.append(np.asarray(i, dtype=int) + offsets[p])
    sb = np.concatenate(sb) if sb else np.zeros(0, int)
    sn = np.concatenate(sn) if sn else np.zeros(0, int)
    order = np.argsort(sb, kind="stable")
    data = {
        "x": np.round(xyz[:, 0], 2).tolist(), "y": np.round(xyz[:, 1], 2).tolist(), "z": np.round(xyz[:, 2], 2).tolist(),
        "p": pop_ix, "pops": list(populations), "colors": [POPULATION_COLORS[p] for p in populations],
        "counts": [int((tab.population == p).sum()) for p in populations],
        "size": [2.2 if p == "KC" else 3.2 if p in ("PN", "DAN") else 5.0 for p in populations],
        "sb": sb[order].tolist(), "sn": sn[order].tolist(), "n_bins": n_bins, "bin_ms": bin_ms,
        "events": {int(k): v for k, v in (events or {}).items()},
    }
    html = (TEMPLATE.replace("__TITLE__", title).replace("__SUBTITLE__", subtitle).replace("__NOTE__", note)
            .replace("__DATA__", json.dumps(data, separators=(",", ":"))))
    out_path = Path(out_path)
    out_path.write_text(html, encoding="utf8")
    return out_path
