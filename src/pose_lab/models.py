"""Core data model: Keypoint, Pose, and a synthetic standing pose factory."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from .geometry import bounding_box, centroid

@dataclass
class Keypoint:
    name:str; x:float; y:float; confidence:float=1.0; z:float=0.0; visible:bool=True
    @property
    def point(self): return (self.x,self.y)
    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls,d):
        return cls(name=str(d["name"]),x=float(d["x"]),y=float(d["y"]),
                   confidence=float(d.get("confidence",1.0)),z=float(d.get("z",0.0)),
                   visible=bool(d.get("visible",True)))

@dataclass
class Pose:
    keypoints:list=field(default_factory=list)
    pose_id:str="pose-1"; label:str=""; timestamp:float=0.0
    image_width:float=640.0; image_height:float=480.0
    def names(self): return [k.name for k in self.keypoints]
    def get(self,name):
        for k in self.keypoints:
            if k.name==name: return k
        return None
    def require(self,name):
        k=self.get(name)
        if k is None: raise KeyError(f"missing keypoint: {name}")
        return k
    def point(self,name): return self.require(name).point
    def has(self,*names): return all(self.get(n) is not None for n in names)
    def visible_keypoints(self,min_confidence=0.0):
        return [k for k in self.keypoints if k.visible and k.confidence>=min_confidence]
    def mean_confidence(self):
        return sum(k.confidence for k in self.keypoints)/len(self.keypoints) if self.keypoints else 0.0
    def bbox(self): return bounding_box([k.point for k in self.keypoints])
    def center(self): return centroid([k.point for k in self.keypoints])
    def copy(self):
        return Pose([Keypoint(**k.to_dict()) for k in self.keypoints],self.pose_id,self.label,
                    self.timestamp,self.image_width,self.image_height)
    def to_dict(self):
        return {"pose_id":self.pose_id,"label":self.label,"timestamp":self.timestamp,
                "image_width":self.image_width,"image_height":self.image_height,
                "keypoints":[k.to_dict() for k in self.keypoints]}
    @classmethod
    def from_dict(cls,d):
        kps=d.get("keypoints",[])
        if isinstance(kps,dict):  # {name:[x,y]} or {name:{x,y}}
            items=[]
            for name,v in kps.items():
                if isinstance(v,(list,tuple)):
                    items.append(Keypoint(name,float(v[0]),float(v[1]),
                                          float(v[2]) if len(v)>2 else 1.0))
                else:
                    items.append(Keypoint.from_dict({**v,"name":name}))
            kps=items
        else:
            kps=[Keypoint.from_dict(k) for k in kps]
        return cls(kps,str(d.get("pose_id","pose-1")),str(d.get("label","")),
                   float(d.get("timestamp",0.0)),float(d.get("image_width",640.0)),
                   float(d.get("image_height",480.0)))
    def __len__(self): return len(self.keypoints)
    def __iter__(self): return iter(self.keypoints)

# Image coordinates: x right, y down. A neutral standing figure in a 640x480 frame.
_STANDING={"nose":(320,60),"left_eye":(310,55),"right_eye":(330,55),"left_ear":(300,58),
"right_ear":(340,58),"left_shoulder":(280,110),"right_shoulder":(360,110),
"left_elbow":(255,180),"right_elbow":(385,180),"left_wrist":(245,250),"right_wrist":(395,250),
"left_hip":(295,260),"right_hip":(345,260),"left_knee":(290,350),"right_knee":(350,350),
"left_ankle":(288,440),"right_ankle":(352,440)}

def standing_pose(pose_id="standing-1",label="standing",confidence=0.98):
    return Pose([Keypoint(n,float(x),float(y),confidence) for n,(x,y) in _STANDING.items()],
                pose_id=pose_id,label=label)
def arms_raised_pose(pose_id="arms-up-1"):
    p=standing_pose(pose_id,"arms_raised")
    for name,(x,y) in {"left_elbow":(265,55),"right_elbow":(375,55),
                       "left_wrist":(260,10),"right_wrist":(380,10)}.items():
        k=p.require(name); k.x,k.y=float(x),float(y)
    return p
def t_pose(pose_id="t-pose-1"):
    p=standing_pose(pose_id,"t_pose")
    for name,(x,y) in {"left_elbow":(200,110),"right_elbow":(440,110),
                       "left_wrist":(120,110),"right_wrist":(520,110)}.items():
        k=p.require(name); k.x,k.y=float(x),float(y)
    return p
def sitting_pose(pose_id="sitting-1"):
    p=standing_pose(pose_id,"sitting")
    for name,(x,y) in {"left_knee":(230,285),"right_knee":(410,285),
                       "left_ankle":(235,400),"right_ankle":(405,400)}.items():
        k=p.require(name); k.x,k.y=float(x),float(y)
    return p
