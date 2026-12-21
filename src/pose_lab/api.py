"""High-level API facade: PoseLab ties every subsystem together."""
from __future__ import annotations
from . import augmentation, classification, dataset, filtering, metrics, normalization
from . import reporting, sequence as sequence_mod, validation, visualization
from .biomechanics import all_joint_angles, range_of_motion
from .models import Pose, standing_pose, arms_raised_pose, t_pose, sitting_pose
from .persistence import PoseStore

class PoseLab:
    """API-like entry point. All methods accept Pose objects or plain dicts."""
    def __init__(self,store_path=None):
        self.store=PoseStore(store_path) if store_path else None
    @staticmethod
    def _coerce(pose):
        return pose if isinstance(pose,Pose) else Pose.from_dict(pose)
    def analyze(self,pose): return reporting.pose_report(self._coerce(pose))
    def classify(self,pose): return classification.classify_pose(self._coerce(pose))[0]
    def angles(self,pose): return all_joint_angles(self._coerce(pose))
    def validate(self,pose,**kw): return validation.validate_pose(self._coerce(pose),**kw)
    def normalize(self,pose,mode="torso"):
        return normalization.normalize_pose(self._coerce(pose),mode)
    def flip(self,pose): return normalization.flip_horizontal(self._coerce(pose))
    def compare(self,pred,gt):
        return reporting.comparison_report(self._coerce(pred),self._coerce(gt))
    def metrics(self,pred,gt):
        return metrics.compare_poses(self._coerce(pred),self._coerce(gt))
    def augment(self,pose,seed=0): return augmentation.augment(self._coerce(pose),seed)
    def render_ascii(self,pose,**kw): return visualization.ascii_render(self._coerce(pose),**kw)
    def render_svg(self,pose,**kw): return visualization.svg_render(self._coerce(pose),**kw)
    def markdown_report(self,pose): return reporting.markdown_report(self._coerce(pose))
    def analyze_sequence(self,poses):
        poses=[self._coerce(p) for p in poses]
        report=reporting.sequence_report(poses)
        report["motion_energy"]=sequence_mod.motion_energy(poses)
        return report
    def smooth_sequence(self,poses,alpha=0.5):
        return filtering.smooth_pose_sequence([self._coerce(p) for p in poses],alpha)
    def range_of_motion(self,poses,joint):
        return range_of_motion([self._coerce(p) for p in poses],joint)
    def save_dataset(self,poses,path):
        return dataset.save_poses_json([self._coerce(p) for p in poses],path)
    def load_dataset(self,path): return dataset.load_poses_json(path)
    def store_pose(self,pose,overwrite=False):
        if self.store is None: raise RuntimeError("no store configured")
        pose_id=self.store.add(self._coerce(pose),overwrite=overwrite)
        self.store.save(); return pose_id
    @staticmethod
    def demo_poses():
        return [standing_pose(),arms_raised_pose(),t_pose(),sitting_pose()]
