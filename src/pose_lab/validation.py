"""Validation of poses and sequences with structured issue reporting."""
from __future__ import annotations
import math
from .skeleton import get_skeleton

class ValidationError(ValueError):
    def __init__(self,issues):
        self.issues=list(issues)
        super().__init__("; ".join(self.issues))

def validate_pose(pose,skeleton="coco",require_all=False,min_confidence=0.0):
    issues=[]; names=pose.names()
    if not names: issues.append("pose has no keypoints")
    seen=set()
    for name in names:
        if name in seen: issues.append(f"duplicate keypoint: {name}")
        seen.add(name)
    known=set(get_skeleton(skeleton).keypoints)
    for k in pose.keypoints:
        if k.name not in known: issues.append(f"unknown keypoint: {k.name}")
        if not (math.isfinite(k.x) and math.isfinite(k.y)):
            issues.append(f"non-finite coordinate: {k.name}")
        if not 0.0<=k.confidence<=1.0:
            issues.append(f"confidence out of [0,1]: {k.name}={k.confidence}")
        elif k.confidence<min_confidence:
            issues.append(f"low confidence: {k.name}={k.confidence:.3f}")
    if require_all:
        for name in sorted(known-seen): issues.append(f"missing keypoint: {name}")
    if pose.image_width<=0 or pose.image_height<=0:
        issues.append("image dimensions must be positive")
    return issues
def assert_valid_pose(pose,**kwargs):
    issues=validate_pose(pose,**kwargs)
    if issues: raise ValidationError(issues)
    return pose
def validate_sequence(poses,**kwargs):
    issues=[]
    last_t=None
    for i,pose in enumerate(poses):
        for issue in validate_pose(pose,**kwargs):
            issues.append(f"pose[{i}] {pose.pose_id}: {issue}")
        if last_t is not None and pose.timestamp<last_t:
            issues.append(f"pose[{i}] timestamp goes backwards")
        last_t=pose.timestamp
    return issues
def quality_grade(pose):
    """A-F grade from mean confidence and visible fraction."""
    if not len(pose): return "F"
    visible=sum(1 for k in pose.keypoints if k.visible)/len(pose)
    score=0.7*pose.mean_confidence()+0.3*visible
    for cutoff,grade in ((0.9,"A"),(0.75,"B"),(0.6,"C"),(0.4,"D")):
        if score>=cutoff: return grade
    return "F"
