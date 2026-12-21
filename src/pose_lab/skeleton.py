"""Skeleton topology definitions (COCO-17 and a compact 13-point layout)."""
from __future__ import annotations
from dataclasses import dataclass

COCO_KEYPOINTS=["nose","left_eye","right_eye","left_ear","right_ear","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle"]
COCO_EDGES=[("left_shoulder","right_shoulder"),("left_shoulder","left_elbow"),("left_elbow","left_wrist"),("right_shoulder","right_elbow"),("right_elbow","right_wrist"),("left_shoulder","left_hip"),("right_shoulder","right_hip"),("left_hip","right_hip"),("left_hip","left_knee"),("left_knee","left_ankle"),("right_hip","right_knee"),("right_knee","right_ankle"),("nose","left_eye"),("nose","right_eye"),("left_eye","left_ear"),("right_eye","right_ear")]
# COCO OKS sigmas (per-keypoint falloff constants)
COCO_SIGMAS={"nose":0.026,"left_eye":0.025,"right_eye":0.025,"left_ear":0.035,"right_ear":0.035,"left_shoulder":0.079,"right_shoulder":0.079,"left_elbow":0.072,"right_elbow":0.072,"left_wrist":0.062,"right_wrist":0.062,"left_hip":0.107,"right_hip":0.107,"left_knee":0.087,"right_knee":0.087,"left_ankle":0.089,"right_ankle":0.089}
COMPACT_KEYPOINTS=["nose","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle"]
COMPACT_EDGES=[e for e in COCO_EDGES if e[0] in COMPACT_KEYPOINTS and e[1] in COMPACT_KEYPOINTS]
LEFT_RIGHT_PAIRS=[("left_eye","right_eye"),("left_ear","right_ear"),("left_shoulder","right_shoulder"),("left_elbow","right_elbow"),("left_wrist","right_wrist"),("left_hip","right_hip"),("left_knee","right_knee"),("left_ankle","right_ankle")]
JOINT_TRIPLETS={"left_elbow":("left_shoulder","left_elbow","left_wrist"),"right_elbow":("right_shoulder","right_elbow","right_wrist"),"left_knee":("left_hip","left_knee","left_ankle"),"right_knee":("right_hip","right_knee","right_ankle"),"left_shoulder":("left_elbow","left_shoulder","left_hip"),"right_shoulder":("right_elbow","right_shoulder","right_hip"),"left_hip":("left_shoulder","left_hip","left_knee"),"right_hip":("right_shoulder","right_hip","right_knee"),"left_ankle":("left_knee","left_ankle","left_hip"),"right_ankle":("right_knee","right_ankle","right_hip")}

@dataclass(frozen=True)
class SkeletonDefinition:
    name:str; keypoints:tuple; edges:tuple
    def index(self,name): return self.keypoints.index(name)
    def neighbors(self,name):
        out=[]
        for a,b in self.edges:
            if a==name: out.append(b)
            elif b==name: out.append(a)
        return out
    def __len__(self): return len(self.keypoints)

_SKELETONS={"coco":SkeletonDefinition("coco",tuple(COCO_KEYPOINTS),tuple(COCO_EDGES)),
            "compact":SkeletonDefinition("compact",tuple(COMPACT_KEYPOINTS),tuple(COMPACT_EDGES))}
def get_skeleton(name="coco"):
    try: return _SKELETONS[name.lower()]
    except KeyError: raise ValueError(f"unknown skeleton: {name!r} (have {sorted(_SKELETONS)})") from None
def available_skeletons(): return sorted(_SKELETONS)
def flip_name(name):
    if name.startswith("left_"): return "right_"+name[5:]
    if name.startswith("right_"): return "left_"+name[6:]
    return name
