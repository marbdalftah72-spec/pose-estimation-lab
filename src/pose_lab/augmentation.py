"""Deterministic pose augmentation for training-data style transforms."""
from __future__ import annotations
import random
from .geometry import rotate_point
from .normalization import flip_horizontal, scale_pose, translate_pose

def rotate_pose(pose,degrees,center=None):
    c=center or pose.center(); p=pose.copy()
    for k in p.keypoints: k.x,k.y=rotate_point(k.point,degrees,c)
    return p
def add_gaussian_noise(pose,sigma=2.0,seed=0):
    rng=random.Random(seed); p=pose.copy()
    for k in p.keypoints:
        k.x+=rng.gauss(0,sigma); k.y+=rng.gauss(0,sigma)
    return p
def jitter_confidence(pose,amount=0.05,seed=0):
    rng=random.Random(seed); p=pose.copy()
    for k in p.keypoints:
        k.confidence=max(0.0,min(1.0,k.confidence+rng.uniform(-amount,amount)))
    return p
def occlude_keypoints(pose,names):
    p=pose.copy()
    for name in names:
        k=p.get(name)
        if k is not None: k.visible=False; k.confidence=0.0
    return p
def random_occlusion(pose,count=2,seed=0):
    rng=random.Random(seed)
    names=rng.sample(pose.names(),min(count,len(pose)))
    return occlude_keypoints(pose,names)
def augment(pose,seed=0):
    """Combined flip-free augmentation: small rotation, scale, shift, noise."""
    rng=random.Random(seed)
    p=rotate_pose(pose,rng.uniform(-8,8))
    p=scale_pose(p,rng.uniform(0.9,1.1),center=p.center())
    p=translate_pose(p,rng.uniform(-10,10),rng.uniform(-10,10))
    p=add_gaussian_noise(p,sigma=1.5,seed=seed+1)
    return p
def augment_dataset(poses,copies=2,seed=0):
    out=[]
    for i,pose in enumerate(poses):
        out.append(pose)
        for c in range(copies):
            out.append(augment(pose,seed=seed+i*100+c))
    return out
__all__=["rotate_pose","add_gaussian_noise","jitter_confidence","occlude_keypoints",
         "random_occlusion","augment","augment_dataset","flip_horizontal"]
