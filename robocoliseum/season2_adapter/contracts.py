"""Read-only official configuration identities, conversions and URDF bounds.

Only the two pure CPU utility modules and explicitly selected robot JSON/URDF
are loaded. No simulator, task, demonstration or evaluator modules are imported.
"""
import ast
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from season1_adapter.kinematics import vector

OFFICIAL = Path(__file__).resolve().parents[2]/"third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark"

def canonical():
    namespace = {"__name__": "season2_canonical_conversions"}
    post = OFFICIAL/"utils/infer_post_process.py"
    names = OFFICIAL/"utils/name_utils.py"
    exec(compile(post.read_text(), str(post), "exec"), namespace)
    tree = ast.parse(names.read_text(), filename=str(names))
    # Bind its one local import to the exact module above, without importing the
    # simulation package (which can initialize heavyweight native backends).
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == "geniesim_benchmark.utils.infer_post_process")]
    exec(compile(tree, str(names), "exec"), namespace)
    return namespace["ROBOT_CONFIGS"], {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (post,names)}

class RobotContract:
    def __init__(self, robot_config, runtime):
        if runtime not in ("isaac","newton","libuipc","mujoco"):
            raise ValueError("unsupported runtime contract")
        registry, self.canonical_hashes = canonical()
        if robot_config not in registry or not registry[robot_config].get("robot_type"):
            raise ValueError("unsupported explicit robot_config; canonical wire tags required")
        if runtime != "isaac" and robot_config != "G2_crsB_wuji":
            raise ValueError("native runtime requires official Wuji contract")
        self.identity,self.runtime = robot_config,runtime
        self.cfg = dict(registry[robot_config])
        self.arm_names=tuple(self.cfg["arm_joints"])
        self.grip_names=tuple(self.cfg["gripper_joints"])
        self.waist_names=tuple(self.cfg.get("waist_joints",()))
        self.arm_dof=len(self.arm_names)//2
        self.effector_dim=len(self.grip_names)//2
        self.movable_arms=("right",) if robot_config in ("arx","agilex") else ("left","right")
        self.supports_wheels=runtime=="isaac" and robot_config=="G2_crsB_90d_wbc"
        config_path=OFFICIAL/"app/robot_cfg"/(robot_config+".json")
        raw=config_path.read_bytes(); config=json.loads(raw)
        self.config_sha256=hashlib.sha256(raw).hexdigest()
        self.end_links=dict(config["gripper"]["end_effector_name"])
        self.urdf_path=OFFICIAL/"app/robot_cfg"/config["robot"]["urdf_name"].lstrip("/")
        data=self.urdf_path.read_bytes(); self.urdf_sha256=hashlib.sha256(data).hexdigest()
        joints={j.get("name"):j for j in ET.fromstring(data).findall("joint")}
        def bounds(names):
            result=[]
            for name in names:
                j=joints.get(name)
                if j is None and self.identity == "arx" and name.endswith("active_joint"):
                    # Official ARX wire names use active_joint while this URDF
                    # names the driven prismatic finger inner_joint.
                    j=joints.get(name.replace("active_joint", "inner_joint"))
                if j is None: raise ValueError("official URDF missing joint: "+name)
                lim=j.find("limit")
                if lim is None:
                    raise ValueError("official URDF missing joint limits: "+name)
                lo=float(lim.get("lower","nan")); hi=float(lim.get("upper","nan"))
                if not np.isfinite([lo,hi]).all() or lo>hi: raise ValueError("unsupported URDF bounds: "+name)
                result.append((lo,hi))
            return np.asarray(result,float).reshape(-1,2)
        self.arm_bounds=bounds(self.arm_names); self.grip_bounds=bounds(self.grip_names)
        self.waist_bounds=bounds(self.waist_names)
        self.lower,self.upper=self.arm_bounds.T
    def to_wire(self, raw):
        raw=vector(raw,len(self.grip_names)); half=self.effector_dim
        obs={"states":{"left_gripper":raw[:half].tolist(),"right_gripper":raw[half:].tolist()}}
        self.cfg["label_state"](obs,self.cfg)
        return np.array(obs["states"]["left_gripper"]+obs["states"]["right_gripper"])
    def to_physical(self, wire):
        return np.asarray(self.cfg["process_gripper_action"](vector(wire,len(self.grip_names)),self.cfg),float)
    def wire_from_unit(self, opening):
        if self.effector_dim!=1: raise ValueError("Wuji requires 20 absolute hand joint values")
        # Physical gripper endpoints come from the URDF, intersected with the
        # canonical conversion's saturation interval, never from wire tags.
        lo,hi=self.grip_bounds[0]
        if "gripper_scale" in self.cfg: lo=max(0.,lo); hi=min(hi,self.cfg["limit_val"])
        return float(self.to_wire([lo+opening*(hi-lo)]*2)[0])
    def validate_observation(self,obs):
        if (obs.robot_type,obs.ee_type)!=(self.cfg["robot_type"],self.cfg["ee_type"]):
            raise ValueError("request tags disagree with explicit robot_config")
        if obs.raw.get("robot_config",self.identity)!=self.identity: raise ValueError("request configuration identity mismatch")
        if type(obs.raw.get("episode_done", False)) is not bool:
            raise ValueError("episode_done must be boolean")
        vector(obs.arm_joints,len(self.arm_names)); vector(obs.grippers,len(self.grip_names))
        if obs.waist_joints: vector(obs.waist_joints,len(self.waist_names))
        if self.runtime=="mujoco": self.native_bounds(obs.raw.get("action_contract"))
    def native_bounds(self,contract):
        if not isinstance(contract,dict) or contract.get("version")!=1 or contract.get("kind")!="JOINT_ABS" or contract.get("units")!="radians" or contract.get("dimension")!=54 or contract.get("joint_names")!=list(self.arm_names+self.grip_names):
            raise ValueError("unsupported MuJoCo action_contract")
        a=np.asarray(contract.get("bounds"),float)
        if a.shape!=(54,2) or not np.isfinite(a).all() or np.any(a[:,0]>a[:,1]):raise ValueError("invalid native joint bounds")
        return a
    def provenance(self):
        return {"robot_config":self.identity,"runtime":self.runtime,"robot_config_sha256":self.config_sha256,"robot_urdf_sha256":self.urdf_sha256,"canonical_sha256":self.canonical_hashes}
