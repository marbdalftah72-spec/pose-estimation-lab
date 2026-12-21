"""Pose normalization: centering, scaling, flipping, coordinate conversion."""
from __future__ import annotations
import math
from .geometry import midpoint, distance
from .skeleton import flip_name

def hip_center(pose):
    return midpoint(pose.point("left_hip"),pose.point("right_hip"))
def shoulder_center(pose):
    return midpoint(pose.point("left_shoulder"),pose.point("right_shoulder"))
def torso_length(pose):
    return distance(hip_center(pose),shoulder_center(pose))
def translate_pose(pose,dx,dy):
    p=pose.copy()
    for k in p.keypoints: k.x+=dx; k.y+=dy
    return p
def scale_pose(pose,factor,center=(0.0,0.0)):
    if factor<=0: raise ValueError("factor must be positive")
    p=pose.copy()
    for k in p.keypoints:
        k.x=center[0]+(k.x-center[0])*factor; k.y=center[1]+(k.y-center[1])*factor
    return p
def normalize_pose(pose,mode="torso"):
    """Center on hips; scale by torso length (or bbox height / shoulder width)."""
    cx,cy=hip_center(pose)
    if mode=="torso": s=torso_length(pose)
    elif mode=="bbox":
        b=pose.bbox(); s=max(b[3]-b[1],b[2]-b[0])
    elif mode=="shoulder": s=distance(pose.point("left_shoulder"),pose.point("right_shoulder"))
    else: raise ValueError(f"unknown normalize mode: {mode}")
    if s==0: raise ValueError("degenerate pose: zero scale")
    p=pose.copy()
    for k in p.keypoints: k.x=(k.x-cx)/s; k.y=(k.y-cy)/s
    return p
def flip_horizontal(pose,width=None):
    """Mirror x and swap left/right keypoint names."""
    w=pose.image_width if width is None else width
    p=pose.copy()
    for k in p.keypoints:
        k.x=w-k.x; k.name=flip_name(k.name)
    return p
def to_relative(pose):
    """Convert pixel coords to [0,1] relative to image size."""
    p=pose.copy()
    for k in p.keypoints:
        k.x/=pose.image_width; k.y/=pose.image_height
    return p
def to_pixels(pose):
    p=pose.copy()
    for k in p.keypoints:
        k.x*=pose.image_width; k.y*=pose.image_height
    return p
def procrustes_align(source,target):
    """Similarity-align source onto target (translation+uniform scale, no rotation
    search beyond closed-form 2D Kabsch). Returns aligned copy of source."""
    names=[n for n in source.names() if target.get(n) is not None]
    if len(names)<2: raise ValueError("need at least 2 shared keypoints")
    sx=sum(source.point(n)[0] for n in names)/len(names)
    sy=sum(source.point(n)[1] for n in names)/len(names)
    tx=sum(target.point(n)[0] for n in names)/len(names)
    ty=sum(target.point(n)[1] for n in names)/len(names)
    num=den=0.0; a=b=0.0
    for n in names:
        px,py=source.point(n)[0]-sx,source.point(n)[1]-sy
        qx,qy=target.point(n)[0]-tx,target.point(n)[1]-ty
        a+=px*qx+py*qy; b+=px*qy-py*qx; den+=px*px+py*py
    if den==0: raise ValueError("degenerate source pose")
    # optimal similarity: scale*cos = a/den, scale*sin = b/den
    c,s=a/den,b/den
    p=source.copy()
    for k in p.keypoints:
        px,py=k.x-sx,k.y-sy
        k.x=tx+px*c-py*s; k.y=ty+px*s+py*c
    return p
