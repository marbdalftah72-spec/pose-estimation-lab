"""JSON-file pose store with CRUD, label search, and import/export."""
from __future__ import annotations
import json
from pathlib import Path
from .models import Pose

class PoseStore:
    def __init__(self,path):
        self.path=Path(path); self._poses={}
        if self.path.exists(): self.load()
    def load(self):
        data=json.loads(self.path.read_text(encoding="utf-8"))
        self._poses={p["pose_id"]:Pose.from_dict(p) for p in data.get("poses",[])}
        return len(self._poses)
    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        data={"format":"pose-lab/store-1","poses":[p.to_dict() for p in self._poses.values()]}
        self.path.write_text(json.dumps(data,indent=2),encoding="utf-8")
        return str(self.path)
    def add(self,pose,overwrite=False):
        if pose.pose_id in self._poses and not overwrite:
            raise ValueError(f"duplicate pose_id: {pose.pose_id}")
        self._poses[pose.pose_id]=pose; return pose.pose_id
    def get(self,pose_id):
        if pose_id not in self._poses: raise KeyError(pose_id)
        return self._poses[pose_id]
    def delete(self,pose_id):
        if pose_id not in self._poses: raise KeyError(pose_id)
        del self._poses[pose_id]
    def list_ids(self): return sorted(self._poses)
    def all(self): return [self._poses[k] for k in self.list_ids()]
    def find_by_label(self,label):
        return [p for p in self.all() if p.label==label]
    def labels(self):
        counts={}
        for p in self._poses.values(): counts[p.label]=counts.get(p.label,0)+1
        return counts
    def __len__(self): return len(self._poses)
    def __contains__(self,pose_id): return pose_id in self._poses
