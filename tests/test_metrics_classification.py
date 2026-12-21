import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_lab.models import standing_pose, arms_raised_pose, t_pose, sitting_pose
from pose_lab.normalization import translate_pose
from pose_lab.metrics import mpjpe, pmpjpe, pck, oks, compare_poses, dataset_metrics, low_confidence_keypoints
from pose_lab.classification import classify_pose, classify_sequence, arms_raised, is_t_pose
from pose_lab.biomechanics import joint_angle, all_joint_angles, symmetry_score, trunk_lean_degrees, range_of_motion, limb_lengths

class MetricsTests(unittest.TestCase):
    def test_mpjpe_identical_zero(self): self.assertEqual(mpjpe(standing_pose(),standing_pose()),0.0)
    def test_mpjpe_shift(self):
        self.assertAlmostEqual(mpjpe(translate_pose(standing_pose(),3,4),standing_pose()),5.0)
    def test_pmpjpe_removes_shift(self):
        self.assertAlmostEqual(pmpjpe(translate_pose(standing_pose(),30,40),standing_pose()),0.0,places=6)
    def test_pck_perfect(self): self.assertEqual(pck(standing_pose(),standing_pose()),1.0)
    def test_pck_far(self): self.assertEqual(pck(translate_pose(standing_pose(),500,0),standing_pose(),0.1),0.0)
    def test_oks_perfect(self): self.assertAlmostEqual(oks(standing_pose(),standing_pose()),1.0)
    def test_oks_decays(self):
        near=oks(translate_pose(standing_pose(),5,0),standing_pose())
        far=oks(translate_pose(standing_pose(),60,0),standing_pose())
        self.assertGreater(near,far)
    def test_compare_keys(self):
        m=compare_poses(standing_pose(),standing_pose())
        for k in ("mpjpe","pmpjpe","pck_0.2","oks","per_keypoint_error"): self.assertIn(k,m)
    def test_dataset_metrics(self):
        m=dataset_metrics([(standing_pose(),standing_pose())]*3)
        self.assertEqual(m["count"],3); self.assertEqual(m["oks"],1.0)
    def test_low_confidence(self):
        p=standing_pose(); p.require("nose").confidence=0.2
        self.assertEqual(low_confidence_keypoints(p),["nose"])

class ClassificationTests(unittest.TestCase):
    def test_standing(self): self.assertEqual(classify_pose(standing_pose())[0],"standing")
    def test_arms_raised(self):
        self.assertTrue(arms_raised(arms_raised_pose()))
        self.assertEqual(classify_pose(arms_raised_pose())[0],"arms_raised")
    def test_t_pose(self):
        self.assertTrue(is_t_pose(t_pose())); self.assertEqual(classify_pose(t_pose())[0],"t_pose")
    def test_sitting(self): self.assertEqual(classify_pose(sitting_pose())[0],"sitting")
    def test_sequence(self):
        r=classify_sequence([standing_pose(),standing_pose(),t_pose()])
        self.assertEqual(r["dominant"],"standing"); self.assertEqual(r["transitions"],1)

class BiomechanicsTests(unittest.TestCase):
    def test_knee_straightish(self): self.assertGreater(joint_angle(standing_pose(),"left_knee"),150)
    def test_unknown_joint(self):
        with self.assertRaises(ValueError): joint_angle(standing_pose(),"tail")
    def test_all_angles(self): self.assertEqual(len(all_joint_angles(standing_pose())),10)
    def test_symmetry_high(self): self.assertGreater(symmetry_score(standing_pose()),0.95)
    def test_trunk_upright(self): self.assertLess(trunk_lean_degrees(standing_pose()),5)
    def test_limb_lengths(self): self.assertIn("left_hip-left_knee",limb_lengths(standing_pose()))
    def test_range_of_motion(self):
        r=range_of_motion([standing_pose(),sitting_pose()],"left_knee")
        self.assertGreater(r["range"],20); self.assertEqual(r["count"],2)

if __name__=="__main__": unittest.main()
