"""Dataset IO: native JSON, COCO-style annotations, and flat CSV."""
from __future__ import annotations
import csv, json
from pathlib import Path
from .models import Pose, Keypoint
from .skeleton import COCO_KEYPOINTS

def save_poses_json(poses,path):
    data={"format":"pose-lab/1","poses":[p.to_dict() for p in poses]}
    Path(path).write_text(json.dumps(data,indent=2),encoding="utf-8")
    return str(path)
def load_poses_json(path):
    data=json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data,dict) and "poses" in data:
        return [Pose.from_dict(p) for p in data["poses"]]
    if isinstance(data,dict):
        return [Pose.from_dict(data)]
    if isinstance(data,list):
        return [Pose.from_dict(p) for p in data]
    raise ValueError("unrecognized pose JSON structure")
def save_pose_json(pose,path):
    Path(path).write_text(json.dumps(pose.to_dict(),indent=2),encoding="utf-8")
    return str(path)
def load_pose_json(path):
    return Pose.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

def to_coco_annotation(pose,annotation_id=1,image_id=1):
    flat=[]; visible=0
    for name in COCO_KEYPOINTS:
        k=pose.get(name)
        if k is None: flat.extend([0.0,0.0,0])
        else:
            v=2 if k.visible and k.confidence>=0.5 else 1
            visible+=1; flat.extend([round(k.x,2),round(k.y,2),v])
    b=pose.bbox()
    return {"id":annotation_id,"image_id":image_id,"category_id":1,
            "keypoints":flat,"num_keypoints":visible,
            "bbox":[round(b[0],2),round(b[1],2),round(b[2]-b[0],2),round(b[3]-b[1],2)],
            "area":round((b[2]-b[0])*(b[3]-b[1]),2),"iscrowd":0}
def from_coco_annotation(ann,pose_id=None):
    flat=ann["keypoints"]; kps=[]
    for i,name in enumerate(COCO_KEYPOINTS):
        x,y,v=flat[i*3],flat[i*3+1],flat[i*3+2]
        if v>0: kps.append(Keypoint(name,float(x),float(y),1.0 if v==2 else 0.5,visible=v==2))
    return Pose(kps,pose_id=pose_id or f"coco-{ann.get('id',1)}")
def export_coco(poses,path):
    data={"images":[],"annotations":[to_coco_annotation(p,i+1,i+1) for i,p in enumerate(poses)],
          "categories":[{"id":1,"name":"person","keypoints":COCO_KEYPOINTS,"skeleton":[]}]}
    Path(path).write_text(json.dumps(data,indent=2),encoding="utf-8")
    return str(path)
def export_csv(poses,path):
    with open(path,"w",newline="",encoding="utf-8") as fh:
        w=csv.writer(fh)
        w.writerow(["pose_id","label","timestamp","keypoint","x","y","confidence","visible"])
        for p in poses:
            for k in p.keypoints:
                w.writerow([p.pose_id,p.label,p.timestamp,k.name,k.x,k.y,k.confidence,int(k.visible)])
    return str(path)
def import_csv(path):
    grouped={}
    with open(path,newline="",encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            pose=grouped.setdefault(row["pose_id"],Pose([],pose_id=row["pose_id"],
                label=row.get("label",""),timestamp=float(row.get("timestamp") or 0)))
            pose.keypoints.append(Keypoint(row["keypoint"],float(row["x"]),float(row["y"]),
                float(row["confidence"]),visible=bool(int(row["visible"]))))
    return list(grouped.values())
def dataset_stats(poses):
    poses=list(poses)
    if not poses: return {"count":0,"labels":{},"mean_confidence":0.0,"keypoints_per_pose":0.0}
    labels={}
    for p in poses: labels[p.label or "unlabeled"]=labels.get(p.label or "unlabeled",0)+1
    return {"count":len(poses),"labels":labels,
            "mean_confidence":sum(p.mean_confidence() for p in poses)/len(poses),
            "keypoints_per_pose":sum(len(p) for p in poses)/len(poses)}
