"""Biomechanics: joint angles, limb lengths, symmetry, range of motion."""
from __future__ import annotations
from .geometry import angle_at_vertex, distance, midpoint
from .skeleton import JOINT_TRIPLETS, LEFT_RIGHT_PAIRS, COCO_EDGES

def joint_angle(pose,joint):
    if joint not in JOINT_TRIPLETS: raise ValueError(f"unknown joint: {joint}")
    a,b,c=JOINT_TRIPLETS[joint]
    return angle_at_vertex(pose.point(a),pose.point(b),pose.point(c))
def all_joint_angles(pose):
    out={}
    for joint in JOINT_TRIPLETS:
        try: out[joint]=joint_angle(pose,joint)
        except (KeyError,ValueError): pass
    return out
def limb_lengths(pose,edges=COCO_EDGES):
    out={}
    for a,b in edges:
        if pose.has(a,b): out[f"{a}-{b}"]=distance(pose.point(a),pose.point(b))
    return out
def symmetry_score(pose):
    """1.0 = perfectly symmetric limb lengths, lower = more asymmetric."""
    ratios=[]
    for left,right in LEFT_RIGHT_PAIRS:
        pass
    pairs=[(("left_shoulder","left_elbow"),("right_shoulder","right_elbow")),
           (("left_elbow","left_wrist"),("right_elbow","right_wrist")),
           (("left_hip","left_knee"),("right_hip","right_knee")),
           (("left_knee","left_ankle"),("right_knee","right_ankle"))]
    for (a,b),(c,d) in pairs:
        if pose.has(a,b,c,d):
            l1=distance(pose.point(a),pose.point(b)); l2=distance(pose.point(c),pose.point(d))
            if max(l1,l2)>0: ratios.append(min(l1,l2)/max(l1,l2))
    return sum(ratios)/len(ratios) if ratios else 0.0
def trunk_lean_degrees(pose):
    """Angle of hip->shoulder trunk from vertical (0 = upright)."""
    from .geometry import angle_between
    hip=midpoint(pose.point("left_hip"),pose.point("right_hip"))
    sho=midpoint(pose.point("left_shoulder"),pose.point("right_shoulder"))
    return angle_between((sho[0]-hip[0],sho[1]-hip[1]),(0.0,-1.0))
def range_of_motion(poses,joint):
    angles=[joint_angle(p,joint) for p in poses if p.has(*JOINT_TRIPLETS[joint])]
    if not angles: raise ValueError("no poses with joint")
    return {"joint":joint,"min":min(angles),"max":max(angles),
            "range":max(angles)-min(angles),"mean":sum(angles)/len(angles),"count":len(angles)}
def center_of_mass_estimate(pose):
    """Crude segment-weighted COM proxy from hip/shoulder midpoints."""
    hip=midpoint(pose.point("left_hip"),pose.point("right_hip"))
    sho=midpoint(pose.point("left_shoulder"),pose.point("right_shoulder"))
    return (0.6*hip[0]+0.4*sho[0],0.6*hip[1]+0.4*sho[1])
