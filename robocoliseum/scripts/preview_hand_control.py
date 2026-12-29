#!/usr/bin/env python3
"""CPU-only Wuji model preview. No simulator, dispatch, or task data."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from season2_adapter.contracts import RobotContract
from season2_adapter.hand import FINGERS, HandModel, HandSettings, hand_targets
from season2_adapter.kinematics import ModelKinematics


def generate_trace(frames=101, duration=2.0):
    if type(frames) is not int or frames < 2 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("at least two frames and positive duration required")
    c = RobotContract("G2_crsB_wuji", "isaac")
    # Interior poses, chosen solely from the official joint limits.
    initial = c.grip_bounds[:, 0] + .28 * np.diff(c.grip_bounds, axis=1)[:, 0]
    s = SimpleNamespace(grippers=initial, waist=np.mean(c.waist_bounds, axis=1),
                        joints=np.mean(c.arm_bounds, axis=1))
    ctl = SimpleNamespace(snapshot=s, hand_settings=HandSettings(reached_m=.00005),
                          hand_models={side: HandModel(c, side) for side in ("left", "right")})
    trace = {"schema_version": 1, "label": "MODEL KINEMATIC PREVIEW",
             "description": "Official URDF joint skeleton; synthetic bounded seed; position IK and joint interpolation only. No physics, real robot, simulator feedback, or evaluation.",
             "reference": "Fingertip markers are official pad-link origins, not verified surface contact points.",
             "units": "metres", "joint_units": "radians", "finger_order": list(FINGERS),
             "urdf_path": str(c.urdf_path), "urdf_sha256": c.urdf_sha256,
             "solver": "season2_adapter.hand.hand_targets(preview=True)",
             "collision_checked": False, "dispatched": False, "hands": {}}
    for side, m in ctl.hand_models.items():
        q0 = initial[m.offset:m.offset+20].copy()
        # Modest flexion/abduction example; FK supplies reachable requests.
        delta = np.tile([.035, .14, .12, .10], 5)
        q_reference = np.clip(q0 + delta, m.lower, m.upper)
        targets = m.fk(q_reference, s)[0]
        report = hand_targets(ctl, {"side": side, "frame": "hand_base", "preview": True,
                                   "targets": dict(zip(FINGERS, targets.tolist())), "duration": duration})
        if report.get("preview") is not True:
            raise RuntimeError("preview planning failed: " + str(report.get("reason", report["status"])))
        goal = q0 + np.array(report["joint_delta"])
        # Each point is independently evaluated through the shared URDF FK.
        chains = [[ModelKinematics(c, side, tip=f"hand_{side[0]}_{finger}_link{j}", hand_only=True)
                   for j in range(1, 5)] for finger in FINGERS]
        out = {"frame": m.base, "joint_names": list(c.grip_names[m.offset:m.offset+20]),
               "bounds_rad": c.grip_bounds[m.offset:m.offset+20].tolist(),
               "targets_m": targets.tolist(), "reference_joints_rad": q_reference.tolist(),
               "solver_report": report, "frames": []}
        for alpha in np.linspace(0, 1, frames):
            q = q0 + (3*alpha**2-2*alpha**3)*(goal-q0)
            tips = m.fk(q, s)[0]
            skeleton = []
            for i, chain in enumerate(chains):
                points = [[0., 0., 0.]]
                points += [k.fk(q, s.waist, s.grippers)[0][:3, 3].tolist() for k in chain]
                points.append(tips[i].tolist())
                skeleton.append(points)
            out["frames"].append({"time_s": float(alpha*duration), "joints_rad": q.tolist(),
                                   "skeleton_m": skeleton, "tips_m": tips.tolist(),
                                   "residual_m": np.linalg.norm(tips-targets, axis=1).tolist()})
        trace["hands"][side] = out
    validate_trace(trace)
    return trace


def validate_trace(trace):
    if trace["finger_order"] != list(FINGERS) or set(trace["hands"]) != {"left", "right"}:
        raise ValueError("incorrect hand/finger order")
    count = None
    for side, hand in trace["hands"].items():
        expected = [f"hand_{side[0]}_{f}_joint{j}" for f in FINGERS for j in range(1, 5)]
        if hand["joint_names"] != expected:
            raise ValueError("incorrect joint order")
        targets = np.asarray(hand["targets_m"], float)
        bounds = np.asarray(hand["bounds_rad"], float)
        if targets.shape != (5, 3) or bounds.shape != (20, 2) or not np.isfinite(targets).all() or not np.isfinite(bounds).all():
            raise ValueError("invalid target/bounds")
        frames = hand["frames"]
        if len(frames) < 2 or (count is not None and count != len(frames)):
            raise ValueError("inconsistent frame count")
        count = len(frames)
        previous = -1.
        for frame in frames:
            t = frame["time_s"]
            if not np.isfinite(t) or t <= previous:
                raise ValueError("non-monotonic time")
            previous = t
            for key, shape in (("joints_rad", (20,)), ("skeleton_m", (5, 6, 3)), ("tips_m", (5, 3)), ("residual_m", (5,))):
                a = np.asarray(frame[key], float)
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError("invalid " + key)
            q = np.asarray(frame["joints_rad"])
            if np.any(q < bounds[:, 0]-1e-10) or np.any(q > bounds[:, 1]+1e-10):
                raise ValueError("joint limit violation")
            if not np.allclose(np.asarray(frame["skeleton_m"])[:, -1], frame["tips_m"]):
                raise ValueError("skeleton endpoints differ")
            if not np.allclose(np.linalg.norm(np.asarray(frame["tips_m"])-targets, axis=1), frame["residual_m"]):
                raise ValueError("residual mismatch")
    return trace


HTML = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wuji hand · MODEL KINEMATIC PREVIEW</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0c1423;color:#e5edf9;font:15px system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:24px}h1{font-size:25px;margin:8px 0}.badge{font-weight:800;color:#ffd27b;letter-spacing:1px}p{color:#afbed4;line-height:1.5}.controls{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:16px;background:#17243b;border-radius:12px}button,select{background:#263d60;color:white;border:1px solid #547296;padding:9px;border-radius:6px}input[type=range]{flex:1;min-width:160px}.views{display:flex;gap:16px;margin-top:16px}.hand{flex:1;min-width:0;background:#111e32;border:1px solid #2b3d56;border-radius:12px;padding:16px}.hand h2{margin:0 0 5px}svg{width:100%;height:auto;background:#101b2d;border-radius:8px;touch-action:none}table{width:100%;border-collapse:collapse;font:12px ui-monospace,monospace}th,td{text-align:left;padding:7px 3px;border-bottom:1px solid #293952}th{color:#9bb0cc}.small{font-size:12px}.legend{display:flex;gap:16px;margin:12px 0;flex-wrap:wrap}.dot{color:#70e7d0}.cross{color:#fff}.hide{display:none}summary{cursor:pointer;color:#aac1df}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#a8bdd8}@media(max-width:850px){.views{flex-direction:column}main{padding:12px}}
</style><main><div class="badge">MODEL KINEMATIC PREVIEW</div><h1>Wuji · both hands, five fingertip targets</h1>
<p>Official URDF joint skeleton. Position IK solved on CPU from synthetic, bounded joint poses.<br><b>No physics, real robot, simulator feedback, or evaluation. No contact or task-success claim.</b></p>
<div class="controls"><button id="play">Pause</button><button id="reset">Restart</button><label>Hand <select id="side"><option value="both">Both hands</option><option value="left">Left</option><option value="right">Right</option></select></label><label>View <select id="view"><option value="iso">3D projection</option><option value="xy">XY</option><option value="xz">XZ</option><option value="yz">YZ</option></select></label><input id="scrub" aria-label="Motion time" type="range" min="0" value="0" step="1"><output id="time"></output></div>
<div class="legend"><span class="dot">● Current FK pad origin</span><span class="cross">× Requested target</span><span>◯ Final IK pad origin</span><span>Dashed line = current residual</span></div>
<div class="views" id="views"></div>
<p class="small">Each hand is shown in its own hand-base frame; panels do not show relative robot placement. Coordinates and residuals are metres. Axes are 0.03 m. Fingertip markers are official pad-link origins, not verified contact surface points. Animation uses cubic joint interpolation; displayed time is nominal, not measured runtime timing. Collision clearance is unverified.</p>
<details><summary>Model provenance and solver details</summary><pre id="meta"></pre></details></main>
<script id="trace" type="application/json">__TRACE__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('trace').textContent);
const colors=['#ffb46e','#7fe7d0','#86baff','#cf9cff','#f78faa'];
const scrub=document.getElementById('scrub'), play=document.getElementById('play');
const count=data.hands.left.frames.length,duration=data.hands.left.frames[count-1].time_s;
scrub.max=count-1;let playing=true,clock=0,last=null;
for(const side of ['left','right']){const el=document.createElement('section');el.id=side;el.className='hand';el.innerHTML=`<h2>${side==='left'?'Left':'Right'} hand</h2><p class="small">${data.hands[side].frame} · metres</p><svg viewBox="0 0 580 410" role="img" aria-label="${side} hand model skeleton"></svg><div class="small stats"></div><table><thead><tr><th>Finger</th><th>Current x,y,z (m)</th><th>Target x,y,z (m)</th><th>Error (m)</th></tr></thead><tbody></tbody></table>`;document.getElementById('views').append(el)}
document.getElementById('meta').textContent=JSON.stringify({source:data.description,urdf:data.urdf_path,sha256:data.urdf_sha256,solver:data.solver,dispatched:data.dispatched,collision_checked:data.collision_checked,final_residual_m:Object.fromEntries(Object.entries(data.hands).map(([s,h])=>[s,h.frames[count-1].residual_m]))},null,2);
function projection(p){const v=document.getElementById('view').value;return v==='xy'?[p[0],-p[1]]:v==='xz'?[p[0],-p[2]]:v==='yz'?[p[1],-p[2]]:[.82*p[0]-.57*p[1],.25*p[0]+.36*p[1]-.9*p[2]]}
function render(){let index=Number(scrub.value);document.getElementById('time').textContent=`${data.hands.left.frames[index].time_s.toFixed(2)} / ${duration.toFixed(2)} s`;
for(const side of ['left','right']){const card=document.getElementById(side),h=data.hands[side],f=h.frames[index],final=h.frames[count-1];card.classList.toggle('hide',document.getElementById('side').value!=='both'&&document.getElementById('side').value!==side);
const all=h.frames.flatMap(x=>x.skeleton_m.flat()).concat(h.targets_m,[[0,0,0],[.03,0,0],[0,.03,0],[0,0,.03]]).map(projection);let xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);let xmin=Math.min(...xs),xmax=Math.max(...xs),ymin=Math.min(...ys),ymax=Math.max(...ys);let scale=Math.min(440/(xmax-xmin||1),290/(ymax-ymin||1));
const pt=p=>{let a=projection(p);return [290+(a[0]-(xmin+xmax)/2)*scale,205+(a[1]-(ymin+ymax)/2)*scale]};
let shapes='';function line(a,b,color,width=1,dash=''){a=pt(a);b=pt(b);shapes+=`<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${color}" stroke-width="${width}" stroke-dasharray="${dash}"/>`}
function circle(p,r,color,fill){p=pt(p);shapes+=`<circle cx="${p[0]}" cy="${p[1]}" r="${r}" stroke="${color}" stroke-width="2" fill="${fill}"/>`}
function text(p,t,color,dx=8,dy=0){p=pt(p);shapes+=`<text x="${p[0]+dx}" y="${p[1]+dy}" fill="${color}" font-size="12">${t}</text>`}
for(let i=0;i<3;i++){const a=[0,0,0];a[i]=.03;line([0,0,0],a,['#f77979','#88d995','#86baff'][i],2);text(a,['x','y','z'][i]+' .03m','#b7c7df')}
for(let i=0;i<5;i++){const col=colors[i],sk=f.skeleton_m[i];for(let j=1;j<sk.length;j++)line(sk[j-1],sk[j],col,3);for(const p of sk.slice(1,-1))circle(p,3,col,'#132038');line(f.tips_m[i],h.targets_m[i],col,1,'4 4');circle(final.tips_m[i],8,col,'none');circle(f.tips_m[i],4,col,col);let p=pt(h.targets_m[i]);shapes+=`<path d="M${p[0]-5},${p[1]-5}l10,10m0,-10l-10,10" stroke="white" stroke-width="2"/>`;text(f.tips_m[i],data.finger_order[i],col,10,(i%2?13:-10))}
card.querySelector('svg').innerHTML=shapes;card.querySelector('.stats').textContent=`Current maximum residual: ${Math.max(...f.residual_m).toFixed(6)} m · Final IK: ${Math.max(...final.residual_m).toFixed(6)} m`;
card.querySelector('tbody').innerHTML=data.finger_order.map((name,i)=>`<tr><td style="color:${colors[i]}">${name}</td><td>${f.tips_m[i].map(v=>v.toFixed(4)).join(', ')}</td><td>${h.targets_m[i].map(v=>v.toFixed(4)).join(', ')}</td><td>${f.residual_m[i].toFixed(6)}</td></tr>`).join('');}}
play.onclick=()=>{playing=!playing;play.textContent=playing?'Pause':'Play';last=null};document.getElementById('reset').onclick=()=>{clock=0;scrub.value=0;render()};scrub.oninput=()=>{clock=Number(scrub.value)/(count-1)*duration;playing=false;play.textContent='Play';render()};for(const id of ['side','view'])document.getElementById(id).onchange=render;
function tick(now){if(playing&&last!==null){clock+=(now-last)/1000;if(clock>duration+1.3)clock=0;let next=Math.round(Math.min(clock,duration)/duration*(count-1));if(next!==Number(scrub.value)){scrub.value=next;render()}}last=now;requestAnimationFrame(tick)}render();requestAnimationFrame(tick);
</script></html>'''


def write_artifacts(trace, output):
    validate_trace(trace)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(trace, allow_nan=False, separators=(",", ":"))
    (output / "trace.json").write_text(payload + "\n")
    # Escaping < prevents trace strings from ending the JSON script element.
    (output / "index.html").write_text(HTML.replace("__TRACE__", payload.replace("<", "\\u003c")))
    return output / "index.html"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "local_run/hand_preview")
    p.add_argument("--trace", type=Path, help="Render an existing trace instead of running IK")
    p.add_argument("--frames", type=int, default=101)
    p.add_argument("--duration", type=float, default=2.)
    args = p.parse_args()
    trace = json.loads(args.trace.read_text()) if args.trace else generate_trace(args.frames, args.duration)
    path = write_artifacts(trace, args.output)
    print(path)
    print(json.dumps({side: {"final_max_residual_m": max(h["frames"][-1]["residual_m"]),
                             "frames": len(h["frames"]), "dispatch": False}
                      for side, h in trace["hands"].items()}, indent=2))


if __name__ == "__main__":
    main()
