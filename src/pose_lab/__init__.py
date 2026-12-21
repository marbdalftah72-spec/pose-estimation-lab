"""Pose Estimation Lab: keypoint geometry, metrics, classification, reporting."""
from .api import PoseLab
from .models import Keypoint, Pose, standing_pose, arms_raised_pose, t_pose, sitting_pose
from .skeleton import get_skeleton, available_skeletons, COCO_KEYPOINTS, COCO_EDGES
from .classification import classify_pose
from .metrics import mpjpe, pck, oks, compare_poses
from .validation import validate_pose, ValidationError

__version__="1.0.0"
__all__=["PoseLab","Keypoint","Pose","standing_pose","arms_raised_pose","t_pose",
         "sitting_pose","get_skeleton","available_skeletons","COCO_KEYPOINTS","COCO_EDGES",
         "classify_pose","mpjpe","pck","oks","compare_poses","validate_pose",
         "ValidationError","__version__"]
