"""Official-URDF arm FK and bounded full-pose DLS; no collision guarantees.

Wuji endpoint is the configured index fingertip, with measured hand joints
held constant during the arm solve. Native USD/URDF equivalence is unverified.
"""
import hashlib
import xml.etree.ElementTree as ET
import numpy as np
from season1_adapter.kinematics import vector, rotation, rotation_log, checked_rotation

# Feedback-only allowance (~0.0057 degrees), three times the observed 3.34e-5
# rad solver overshoot. Never use this allowance for commands or USD limits.
MEASURED_BOUND_TOLERANCE = 1e-4

def measured_bound_diagnostics(values, bounds, names, source="official"):
    values=np.asarray(values,float); bounds=np.asarray(bounds,float)
    if values.shape!=(len(names),) or bounds.shape!=(len(names),2):
        raise ValueError("invalid measured bound dimensions")
    if not np.isfinite(bounds).all() or np.any(bounds[:,0]>bounds[:,1]):
        raise ValueError("invalid measured bounds")
    result=[]
    for name,value,(lower,upper) in zip(names,values,bounds):
        finite=bool(np.isfinite(value))
        violation=max(float(lower-value),float(value-upper),0.) if finite else None
        if not finite or violation>0:
            result.append({"joint":name,"measured":float(value) if finite else None,
                "lower":float(lower),"upper":float(upper),"units":"radians",
                "bounds_source":source,"violation":violation,
                "measured_bound_tolerance":MEASURED_BOUND_TOLERANCE,
                "status":"near_limit" if finite and violation<=MEASURED_BOUND_TOLERANCE else "invalid"})
    return result

class ModelKinematics:
    frame = "base_link"
    def __init__(self, contract, side, *, tip=None, hand_only=False):
        if contract.runtime != "isaac" or contract.identity in ("arx", "agilex"):
            raise ValueError("EEF disabled: native model equivalence unverified or joint-only robot")
        if side not in ("left", "right"): raise ValueError("invalid side")
        self.contract=contract; self.side=side
        self.names=tuple(contract.cfg[side+"_arm_joints"])
        if hand_only:
            self.frame=f"hand_{side[0]}_base_link"
            self.names=tuple(n for n in contract.grip_names if n.startswith(f"hand_{side[0]}_"))
        self.tip=tip or contract.end_links[side]
        # These are deliberately distinct semantic landmarks; the configured
        # index fingertip is not a grasp centre or palm pose.
        self.semantic_frames={"wrist_link":f"arm_{side[0]}_end_link", "hand_base_link":f"hand_{side[0]}_base_link", "configured_fingertip_link":self.tip, "palm_centre":"undefined", "grasp_centre":"undefined"} if contract.effector_dim==20 else {"configured_endpoint_link":self.tip}
        data=contract.urdf_path.read_bytes()
        self.source_sha256=hashlib.sha256(data).hexdigest()
        if self.source_sha256!=contract.urdf_sha256:raise ValueError("URDF changed after contract construction")
        root=ET.fromstring(data)
        by_child={j.find("child").get("link"):j for j in root.findall("joint")}
        chain=[]; link=self.tip; seen=set()
        while link!=self.frame:
            if link in seen or link not in by_child:raise ValueError("unsupported base-to-endpoint chain")
            seen.add(link); j=by_child[link]; name=j.get("name"); kind=j.get("type")
            if kind not in ("fixed","revolute","prismatic") or j.find("mimic") is not None:raise ValueError("unsupported chain joint")
            if kind!="fixed" and name not in self.names+contract.waist_names+contract.grip_names:raise ValueError("unobserved moving chain joint: "+name)
            origin=j.find("origin"); attrs={} if origin is None else origin.attrib
            r,p,y=vector(list(map(float,attrs.get("rpy","0 0 0").split())),3)
            T=np.eye(4);T[:3,:3]=rotation([0,0,1],y)@rotation([0,1,0],p)@rotation([1,0,0],r)
            T[:3,3]=vector(list(map(float,attrs.get("xyz","0 0 0").split())),3)
            axis=j.find("axis"); a=vector(list(map(float,axis.get("xyz","1 0 0").split())) if axis is not None else [1,0,0],3)
            if kind=="fixed":a=np.array([1.,0.,0.])
            if np.linalg.norm(a)==0:raise ValueError("zero joint axis")
            chain.append((name,kind,T,a/np.linalg.norm(a)))
            link=j.find("parent").get("link")
        self.chain=tuple(reversed(chain))
        if not hand_only and tuple(j[0] for j in self.chain if j[0] in self.names)!=self.names:raise ValueError("arm chain does not match canonical order")
        k=0 if side=="left" else contract.arm_dof
        self.lower=contract.lower[k:k+contract.arm_dof];self.upper=contract.upper[k:k+contract.arm_dof]
        if hand_only:
            k=0 if side=="left" else 20
            self.lower,self.upper=contract.grip_bounds[k:k+20].T
    def fk(self,q,waist,hand):
        c=self.contract
        values=dict(zip(self.names,vector(q,len(self.names))))
        values.update(zip(c.waist_names,vector(waist,len(c.waist_names))))
        values.update(zip(c.grip_names,vector(hand,len(c.grip_names))))
        values.update(zip(self.names,vector(q,len(self.names))))
        T=np.eye(4);positions=[];axes=[];kinds=[];indices=[]
        for name,kind,origin,axis in self.chain:
            T=T@origin
            if name in self.names:
                positions.append(T[:3,3].copy());axes.append(T[:3,:3]@axis);kinds.append(kind);indices.append(self.names.index(name))
            if kind!="fixed":
                M=np.eye(4)
                if kind=="prismatic":M[:3,3]=axis*values[name]
                else:M[:3,:3]=rotation(axis,values[name])
                T=T@M
        J=np.zeros((6,len(self.names)))
        for i,p,a,kind in zip(indices,positions,axes,kinds):
            J[:3,i]=a if kind=="prismatic" else np.cross(a,T[:3,3]-p)
            if kind!="prismatic":J[3:,i]=a
        return T,J
    def jacobian(self,q,waist,hand):return self.fk(q,waist,hand)[1]
    def solve(self,xyz,rotation_matrix,q0,waist,hand,iterations=240):
        xyz=vector(xyz,3);R=checked_rotation(rotation_matrix)
        raw_q=vector(q0,len(self.names)).copy()
        q=np.clip(raw_q,self.lower,self.upper)
        self.seed_diagnostics=measured_bound_diagnostics(raw_q,np.c_[self.lower,self.upper],self.names)
        if any(d["status"]=="invalid" for d in self.seed_diagnostics):raise ValueError("observed seed outside URDF limits")
        best=q.copy();best_cost=float("inf")
        for _ in range(iterations):
            T,J=self.fk(q,waist,hand)
            dp=xyz-T[:3,3];dr=rotation_log(R@T[:3,:3].T)
            error=np.r_[dp,.3*dr];cost=float(error@error)
            if np.isfinite(cost) and cost<best_cost:best=q.copy();best_cost=cost
            if np.linalg.norm(dp)<1e-4 and np.linalg.norm(dr)<1e-3 and np.all(q>=self.lower) and np.all(q<=self.upper):return q,True
            J=J.copy();J[3:]*=.3
            dq=J.T@np.linalg.solve(J@J.T+.0004*np.eye(6),error)
            dq*=min(1.,.1/max(float(np.max(np.abs(dq))),1e-12))
            dq=vector(dq,len(self.names))
            q=np.clip(q+dq,self.lower,self.upper)
        q=np.clip(vector(q,len(self.names)),self.lower,self.upper)
        T,_=self.fk(q,waist,hand)
        error=np.r_[xyz-T[:3,3],.3*rotation_log(R@T[:3,:3].T)]
        cost=float(error@error)
        if np.isfinite(cost) and cost<best_cost:best=q.copy()
        best=np.clip(vector(best,len(self.names)),self.lower,self.upper)
        T,_=self.fk(best,waist,hand)
        ok=np.linalg.norm(xyz-T[:3,3])<1e-4 and np.linalg.norm(rotation_log(R@T[:3,:3].T))<1e-3
        return best,bool(ok)
    def metadata(self):
        return {"measured_bound_tolerance":MEASURED_BOUND_TOLERANCE,"seed_diagnostics":getattr(self,"seed_diagnostics",[]),"frame":self.frame,"link":self.tip,"robot_config":self.contract.identity,"robot_urdf_sha256":self.source_sha256,"source":"official URDF plus observed arm, waist and hand joints","collision_checked":False,"native_usd_equivalence":"unverified","semantic_frames":dict(self.semantic_frames)}
