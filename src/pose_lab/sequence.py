"""Pose sequences: kinematics, interpolation, resampling, smoothness."""
from __future__ import annotations
import math
from .geometry import distance, lerp

class PoseSequence:
    def __init__(self,poses=None,name="sequence"):
        self.poses=list(poses or []); self.name=name
    def __len__(self): return len(self.poses)
    def __iter__(self): return iter(self.poses)
    def __getitem__(self,i): return self.poses[i]
    def add(self,pose): self.poses.append(pose)
    def duration(self):
        return self.poses[-1].timestamp-self.poses[0].timestamp if len(self.poses)>1 else 0.0
    def fps(self):
        d=self.duration()
        return (len(self.poses)-1)/d if d>0 else 0.0
    def to_dict(self): return {"name":self.name,"poses":[p.to_dict() for p in self.poses]}
    @classmethod
    def from_dict(cls,d):
        from .models import Pose
        return cls([Pose.from_dict(p) for p in d.get("poses",[])],d.get("name","sequence"))

def keypoint_trajectory(poses,name):
    return [(p.timestamp,p.point(name)) for p in poses if p.get(name) is not None]
def velocities(poses,name):
    traj=keypoint_trajectory(poses,name); out=[]
    for (t0,p0),(t1,p1) in zip(traj,traj[1:]):
        dt=t1-t0
        out.append(distance(p0,p1)/dt if dt>0 else 0.0)
    return out
def mean_speed(poses,name):
    v=velocities(poses,name); return sum(v)/len(v) if v else 0.0
def path_length(poses,name):
    traj=[p for _,p in keypoint_trajectory(poses,name)]
    return sum(distance(a,b) for a,b in zip(traj,traj[1:]))
def smoothness(poses,name):
    """Mean absolute jerk proxy: mean |v[i+1]-v[i]|; lower is smoother."""
    v=velocities(poses,name)
    if len(v)<2: return 0.0
    return sum(abs(b-a) for a,b in zip(v,v[1:]))/(len(v)-1)
def interpolate_pose(a,b,t):
    if not 0.0<=t<=1.0: raise ValueError("t must be in [0,1]")
    p=a.copy(); p.timestamp=a.timestamp+(b.timestamp-a.timestamp)*t
    for k in p.keypoints:
        other=b.get(k.name)
        if other is not None:
            k.x,k.y=lerp(k.point,other.point,t)
            k.confidence=k.confidence+(other.confidence-k.confidence)*t
    return p
def interpolate_sequence(poses,steps_between=1):
    if steps_between<0: raise ValueError("steps_between must be >= 0")
    if len(poses)<2: return list(poses)
    out=[]
    for a,b in zip(poses,poses[1:]):
        out.append(a)
        for s in range(1,steps_between+1):
            out.append(interpolate_pose(a,b,s/(steps_between+1)))
    out.append(poses[-1]); return out
def downsample(poses,stride=2):
    if stride<1: raise ValueError("stride must be >= 1")
    return list(poses)[::stride]
def motion_energy(poses):
    """Sum of mean keypoint speeds across shared keypoints."""
    if len(poses)<2: return 0.0
    return sum(mean_speed(poses,n) for n in poses[0].names())
