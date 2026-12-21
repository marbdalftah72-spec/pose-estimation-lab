"""Rule-based pose classification from keypoint geometry (image coords, y down)."""
from __future__ import annotations
from .biomechanics import joint_angle, trunk_lean_degrees

def _above(pose,a,b): return pose.point(a)[1] < pose.point(b)[1]
def arms_raised(pose):
    return (_above(pose,"left_wrist","left_shoulder") and
            _above(pose,"right_wrist","right_shoulder"))
def one_arm_raised(pose):
    return _above(pose,"left_wrist","left_shoulder") != _above(pose,"right_wrist","right_shoulder")
def is_t_pose(pose,tolerance=25.0):
    for wrist,shoulder in (("left_wrist","left_shoulder"),("right_wrist","right_shoulder")):
        if abs(pose.point(wrist)[1]-pose.point(shoulder)[1])>tolerance: return False
    span=abs(pose.point("left_wrist")[0]-pose.point("right_wrist")[0])
    shoulders=abs(pose.point("left_shoulder")[0]-pose.point("right_shoulder")[0])
    return span>2.5*shoulders
def is_sitting(pose):
    """Knees strongly bent while hips roughly level with knees."""
    try:
        lk=joint_angle(pose,"left_knee"); rk=joint_angle(pose,"right_knee")
    except (KeyError,ValueError):
        return False
    return lk<120 and rk<120
def is_crouching(pose):
    try:
        return (joint_angle(pose,"left_knee")<100 and joint_angle(pose,"right_knee")<100
                and trunk_lean_degrees(pose)>25)
    except (KeyError,ValueError):
        return False
def is_standing(pose):
    try:
        return (joint_angle(pose,"left_knee")>150 and joint_angle(pose,"right_knee")>150
                and trunk_lean_degrees(pose)<20)
    except (KeyError,ValueError):
        return False
def classify_pose(pose):
    """Return (label, features dict). Priority: t_pose > arms_raised > crouch > sit > stand."""
    features={"arms_raised":arms_raised(pose) if pose.has("left_wrist","right_wrist","left_shoulder","right_shoulder") else False,
              "one_arm_raised":one_arm_raised(pose) if pose.has("left_wrist","right_wrist","left_shoulder","right_shoulder") else False,
              "t_pose":is_t_pose(pose) if pose.has("left_wrist","right_wrist") else False,
              "sitting":is_sitting(pose),"crouching":is_crouching(pose),"standing":is_standing(pose)}
    if features["t_pose"]: label="t_pose"
    elif features["arms_raised"]: label="arms_raised"
    elif features["crouching"]: label="crouching"
    elif features["sitting"]: label="sitting"
    elif features["one_arm_raised"]: label="one_arm_raised"
    elif features["standing"]: label="standing"
    else: label="unknown"
    return label,features
def classify_sequence(poses):
    labels=[classify_pose(p)[0] for p in poses]
    counts={}
    for label in labels: counts[label]=counts.get(label,0)+1
    transitions=sum(1 for a,b in zip(labels,labels[1:]) if a!=b)
    dominant=max(counts,key=counts.get) if counts else "unknown"
    return {"labels":labels,"counts":counts,"transitions":transitions,"dominant":dominant}
