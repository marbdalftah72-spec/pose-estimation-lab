"""Evaluation metrics: MPJPE, PCK, OKS, per-keypoint error, confidence stats."""
from __future__ import annotations
import math
from .geometry import distance
from .skeleton import COCO_SIGMAS
from .normalization import procrustes_align

def _shared(pred,gt):
    names=[n for n in pred.names() if gt.get(n) is not None]
    if not names: raise ValueError("no shared keypoints")
    return names
def per_keypoint_error(pred,gt):
    return {n:distance(pred.point(n),gt.point(n)) for n in _shared(pred,gt)}
def mpjpe(pred,gt):
    """Mean per-joint position error (pixels in input units)."""
    errs=per_keypoint_error(pred,gt); return sum(errs.values())/len(errs)
def pmpjpe(pred,gt):
    """Procrustes-aligned MPJPE."""
    return mpjpe(procrustes_align(pred,gt),gt)
def pck(pred,gt,threshold=0.2,normalizer=None):
    """Percentage of correct keypoints within threshold*normalizer.
    Normalizer defaults to ground-truth bbox diagonal."""
    if normalizer is None:
        b=gt.bbox(); normalizer=math.hypot(b[2]-b[0],b[3]-b[1])
    if normalizer<=0: raise ValueError("normalizer must be positive")
    errs=per_keypoint_error(pred,gt)
    return sum(1 for e in errs.values() if e<=threshold*normalizer)/len(errs)
def oks(pred,gt,area=None,sigmas=None):
    """Object Keypoint Similarity (COCO). Area defaults to GT bbox area."""
    sigmas=sigmas or COCO_SIGMAS
    if area is None:
        b=gt.bbox(); area=max(1.0,(b[2]-b[0])*(b[3]-b[1]))
    total=0.0; count=0
    for n in _shared(pred,gt):
        sigma=sigmas.get(n,0.05); d=distance(pred.point(n),gt.point(n))
        total+=math.exp(-(d*d)/(2*area*sigma*sigma)); count+=1
    return total/count
def oks_curve(pred,gt,thresholds=(0.5,0.6,0.7,0.8,0.9)):
    score=oks(pred,gt)
    return {t:(1.0 if score>=t else 0.0) for t in thresholds}
def mean_confidence(pose): return pose.mean_confidence()
def low_confidence_keypoints(pose,threshold=0.5):
    return [k.name for k in pose.keypoints if k.confidence<threshold]
def compare_poses(pred,gt):
    return {"mpjpe":mpjpe(pred,gt),"pmpjpe":pmpjpe(pred,gt),"pck_0.2":pck(pred,gt,0.2),
            "pck_0.1":pck(pred,gt,0.1),"oks":oks(pred,gt),
            "per_keypoint_error":per_keypoint_error(pred,gt)}
def dataset_metrics(pairs):
    """pairs: iterable of (pred, gt). Returns averaged metrics."""
    pairs=list(pairs)
    if not pairs: raise ValueError("no pairs")
    rows=[compare_poses(p,g) for p,g in pairs]
    keys=["mpjpe","pmpjpe","pck_0.2","pck_0.1","oks"]
    return {k:sum(r[k] for r in rows)/len(rows) for k in keys} | {"count":len(rows)}
