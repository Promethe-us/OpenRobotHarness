#!/usr/bin/env python3
"""Inspect Stage-1 smoke payloads across all 7 Season II embodiments and verify URDF FK."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
SIM_PKG = ROOT / "third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark"
SMOKE_ROOT = ROOT / "local_run/season2_smoke"

sys.path.insert(0, str(SIM_PKG.parent))


def main() -> int:
    summaries = sorted(SMOKE_ROOT.glob("runs/*/step0_payload_summary.json"))
    if not summaries:
        print("No step0_payload_summary.json found under", SMOKE_ROOT)
        return 1

    from geniesim_benchmark.utils.name_utils import ROBOT_CONFIGS

    for sp in summaries:
        d = json.loads(sp.read_text(encoding="utf-8"))
        rc = d["robot_config"]
        cfg_reg = ROBOT_CONFIGS[rc]
        rc_json = json.loads((SIM_PKG / "app/robot_cfg" / f"{rc}.json").read_text())
        urdf_path = SIM_PKG / "app/robot_cfg" / rc_json["robot"]["urdf_name"].lstrip("/")
        model = pin.buildModelFromUrdf(str(urdf_path))
        data = model.createData()

        states = d["states"]
        arms = states["arm_joint_states"]
        grips = states["gripper_states"]
        waist = states.get("waist_joint_states") or []
        head = states.get("head_joint_states") or []
        chassis = states.get("chassis_states") or []

        print(f"\n=== {d['config_name']} ({rc}) ===")
        print(f"  tags: robot_type={d['robot_type']!r} ee_type={d['ee_type']!r} segments={d.get('segments')}")
        print(f"  dims: arm={len(arms)} grip={len(grips)} waist={len(waist)} head={len(head)} chassis={len(chassis)}")
        print(f"  step0 grippers_wire={grips[:4]}{'...' if len(grips) > 4 else ''}")
        for cname, cinfo in d["cameras"].items():
            if "calibration" in cinfo:
                cal = cinfo["calibration"] or {}
                avail = cal.get("available")
                reason = cal.get("reason")
                model_str = cal.get("model")
                print(f"  cam {cname:10s}: {cinfo['width']}x{cinfo['height']} cal_avail={avail} model={model_str} reason={reason}")
            else:
                print(f"  cam {cname:10s}: {cinfo['width']}x{cinfo['height']} valid={cinfo['valid_fraction']:.3f} range=[{cinfo['min_m']}, {cinfo['max_m']}]")

        # Build Pinocchio q and verify FK vs end_pose['base_link']
        q = pin.neutral(model)
        jvals = {}
        jvals.update(zip(cfg_reg["arm_joints"], arms))
        jvals.update(zip(cfg_reg.get("waist_joints", []), waist))
        jvals.update(zip(cfg_reg.get("head_joints", []), head))
        for jname, jval in jvals.items():
            if model.existJointName(jname):
                jid = model.getJointId(jname)
                q[model.joints[jid].idx_q] = float(jval)
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)

        ep_bl = (states.get("end_pose") or {}).get("base_link") or {}
        for side in ("left", "right"):
            ee_link = rc_json["gripper"]["end_effector_name"][side]
            fid = model.getFrameId(ee_link)
            T_pin = data.oMf[fid].homogeneous
            obs_p = ep_bl.get(f"{side}_arm")
            if obs_p:
                pos_obs = np.asarray(obs_p["position"], dtype=float)
                R_obs = Rotation.from_quat(obs_p["orientation"]).as_matrix()
                pos_err_mm = float(np.linalg.norm(T_pin[:3, 3] - pos_obs) * 1000.0)
                rot_err_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(T_pin[:3, :3].T @ R_obs).as_rotvec())))
            else:
                pos_err_mm, rot_err_deg = float("nan"), float("nan")
            # Inspect which local EE axis points in base_link -Z or +X/+Z in neutral / current pose
            R_ee = np.round(T_pin[:3, :3], 3).tolist()
            p_ee = np.round(T_pin[:3, 3], 4).tolist()
            print(f"  FK[{side} -> {ee_link}]: pos={p_ee} pos_err={pos_err_mm:.3f}mm rot_err={rot_err_deg:.3f}deg R={R_ee}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
