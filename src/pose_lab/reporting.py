"""Reporting: structured analysis dicts and Markdown/JSON rendering."""
from __future__ import annotations
import json
from .biomechanics import all_joint_angles, limb_lengths, symmetry_score, trunk_lean_degrees
from .classification import classify_pose, classify_sequence
from .metrics import compare_poses
from .validation import validate_pose, quality_grade

def pose_report(pose):
    label,features=classify_pose(pose)
    b=pose.bbox()
    return {"pose_id":pose.pose_id,"label":pose.label,"classification":label,
            "features":features,"keypoint_count":len(pose),
            "mean_confidence":round(pose.mean_confidence(),4),
            "quality_grade":quality_grade(pose),
            "bbox":[round(v,2) for v in b],
            "joint_angles_deg":{k:round(v,2) for k,v in all_joint_angles(pose).items()},
            "limb_lengths":{k:round(v,2) for k,v in limb_lengths(pose).items()},
            "symmetry_score":round(symmetry_score(pose),4),
            "trunk_lean_deg":round(trunk_lean_degrees(pose),2) if pose.has("left_hip","right_hip","left_shoulder","right_shoulder") else None,
            "validation_issues":validate_pose(pose)}
def sequence_report(poses):
    poses=list(poses); cls=classify_sequence(poses)
    return {"count":len(poses),"classification":cls,
            "mean_confidence":round(sum(p.mean_confidence() for p in poses)/len(poses),4) if poses else 0.0,
            "duration":(poses[-1].timestamp-poses[0].timestamp) if len(poses)>1 else 0.0}
def comparison_report(pred,gt):
    m=compare_poses(pred,gt)
    return {"pred_id":pred.pose_id,"gt_id":gt.pose_id,
            **{k:(round(v,4) if isinstance(v,float) else {n:round(e,2) for n,e in v.items()})
               for k,v in m.items()}}
def markdown_report(pose):
    r=pose_report(pose)
    lines=[f"# Pose Report: {r['pose_id']}","",
           f"- Classification: **{r['classification']}**",
           f"- Keypoints: {r['keypoint_count']}",
           f"- Mean confidence: {r['mean_confidence']}",
           f"- Quality grade: {r['quality_grade']}",
           f"- Symmetry score: {r['symmetry_score']}",
           f"- Trunk lean (deg): {r['trunk_lean_deg']}","",
           "## Joint angles (degrees)","",
           "| Joint | Angle |","|---|---|"]
    for joint,angle in r["joint_angles_deg"].items():
        lines.append(f"| {joint} | {angle} |")
    lines += ["","## Validation",""]
    lines += [f"- {i}" for i in r["validation_issues"]] or ["- No issues found."]
    return "\n".join(lines)+"\n"
def json_report(pose): return json.dumps(pose_report(pose),indent=2)
