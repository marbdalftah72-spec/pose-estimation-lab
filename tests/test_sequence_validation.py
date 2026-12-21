import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_lab.models import standing_pose, Keypoint, Pose
from pose_lab.normalization import translate_pose
from pose_lab.sequence import (PoseSequence, velocities, mean_speed, path_length,
    smoothness, interpolate_pose, interpolate_sequence, downsample, motion_energy)
from pose_lab.validation import validate_pose, assert_valid_pose, validate_sequence, quality_grade, ValidationError

def moving_poses(n=5,step=10.0):
    poses=[]
    for i in range(n):
        p=translate_pose(standing_pose(pose_id=f"f{i}"),i*step,0); p.timestamp=float(i)
        poses.append(p)
    return poses

class SequenceTests(unittest.TestCase):
    def test_sequence_len_duration_fps(self):
        s=PoseSequence(moving_poses()); self.assertEqual(len(s),5)
        self.assertEqual(s.duration(),4.0); self.assertAlmostEqual(s.fps(),1.0)
    def test_velocity_constant(self):
        self.assertTrue(all(abs(v-10.0)<1e-9 for v in velocities(moving_poses(),"nose")))
    def test_mean_speed_and_path(self):
        self.assertAlmostEqual(mean_speed(moving_poses(),"nose"),10.0)
        self.assertAlmostEqual(path_length(moving_poses(),"nose"),40.0)
    def test_smoothness_constant_motion(self):
        self.assertAlmostEqual(smoothness(moving_poses(),"nose"),0.0)
    def test_interpolate_midpoint(self):
        a,b=moving_poses(2,step=100.0); mid=interpolate_pose(a,b,0.5)
        self.assertAlmostEqual(mid.point("nose")[0],a.point("nose")[0]+50)
    def test_interpolate_bad_t(self):
        a,b=moving_poses(2)
        with self.assertRaises(ValueError): interpolate_pose(a,b,1.5)
    def test_interpolate_sequence_count(self):
        self.assertEqual(len(interpolate_sequence(moving_poses(3),steps_between=1)),5)
    def test_downsample(self): self.assertEqual(len(downsample(moving_poses(6),2)),3)
    def test_motion_energy_positive(self): self.assertGreater(motion_energy(moving_poses()),0)
    def test_sequence_dict_roundtrip(self):
        s=PoseSequence(moving_poses(2),"walk"); q=PoseSequence.from_dict(s.to_dict())
        self.assertEqual(q.name,"walk"); self.assertEqual(len(q),2)

class ValidationTests(unittest.TestCase):
    def test_valid_pose_no_issues(self):
        self.assertEqual(validate_pose(standing_pose(),require_all=True),[])
    def test_missing_keypoints(self):
        p=Pose([Keypoint("nose",1,2)])
        self.assertTrue(any("missing" in i for i in validate_pose(p,require_all=True)))
    def test_duplicate_detected(self):
        p=standing_pose(); p.keypoints.append(Keypoint("nose",0,0))
        self.assertTrue(any("duplicate" in i for i in validate_pose(p)))
    def test_confidence_range(self):
        p=standing_pose(); p.require("nose").confidence=1.5
        self.assertTrue(any("confidence" in i for i in validate_pose(p)))
    def test_unknown_keypoint(self):
        p=Pose([Keypoint("tail",1,2)])
        self.assertTrue(any("unknown" in i for i in validate_pose(p)))
    def test_assert_raises(self):
        with self.assertRaises(ValidationError): assert_valid_pose(Pose([]))
    def test_sequence_timestamp_order(self):
        poses=moving_poses(2); poses[1].timestamp=-1
        self.assertTrue(any("backwards" in i for i in validate_sequence(poses)))
    def test_quality_grade(self):
        self.assertEqual(quality_grade(standing_pose(confidence=0.99)),"A")
        self.assertEqual(quality_grade(Pose([])),"F")

if __name__=="__main__": unittest.main()
