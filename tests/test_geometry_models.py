import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_lab.geometry import (Vec2, distance, midpoint, centroid, bounding_box,
    bbox_area, angle_between, angle_at_vertex, rotate_point, lerp)
from pose_lab.models import Keypoint, Pose, standing_pose
from pose_lab.skeleton import get_skeleton, available_skeletons, flip_name

class GeometryTests(unittest.TestCase):
    def test_distance(self): self.assertAlmostEqual(distance((0,0),(3,4)),5.0)
    def test_midpoint(self): self.assertEqual(midpoint((0,0),(4,6)),(2.0,3.0))
    def test_centroid(self): self.assertEqual(centroid([(0,0),(2,2)]),(1.0,1.0))
    def test_centroid_empty(self):
        with self.assertRaises(ValueError): centroid([])
    def test_bounding_box(self):
        self.assertEqual(bounding_box([(1,2),(5,-1),(3,9)]),(1,-1,5,9))
    def test_bbox_area(self): self.assertEqual(bbox_area((0,0,4,3)),12.0)
    def test_angle_right(self): self.assertAlmostEqual(angle_between((1,0),(0,1)),90.0)
    def test_angle_straight(self): self.assertAlmostEqual(angle_between((1,0),(-1,0)),180.0)
    def test_angle_zero_vector(self):
        with self.assertRaises(ValueError): angle_between((0,0),(1,0))
    def test_angle_at_vertex(self):
        self.assertAlmostEqual(angle_at_vertex((1,0),(0,0),(0,1)),90.0)
    def test_rotate_point(self):
        x,y=rotate_point((1,0),90); self.assertAlmostEqual(x,0.0,places=9); self.assertAlmostEqual(y,1.0)
    def test_lerp(self): self.assertEqual(lerp((0,0),(10,20),0.5),(5.0,10.0))
    def test_lerp_bad_t(self):
        with self.assertRaises(ValueError): lerp((0,0),(1,1),2)
    def test_vec2_ops(self):
        v=Vec2(3,4); self.assertEqual(v.norm(),5.0)
        self.assertEqual((v+Vec2(1,1)).to_tuple(),(4,5))
        self.assertAlmostEqual(v.normalized().norm(),1.0)
        self.assertEqual(Vec2(0,0).normalized().to_tuple(),(0.0,0.0))

class ModelTests(unittest.TestCase):
    def test_standing_has_17(self): self.assertEqual(len(standing_pose()),17)
    def test_get_and_require(self):
        p=standing_pose(); self.assertIsNotNone(p.get("nose")); self.assertIsNone(p.get("tail"))
        with self.assertRaises(KeyError): p.require("tail")
    def test_roundtrip_dict(self):
        p=standing_pose(); q=Pose.from_dict(p.to_dict())
        self.assertEqual(q.names(),p.names()); self.assertEqual(q.point("nose"),p.point("nose"))
    def test_from_compact_dict(self):
        p=Pose.from_dict({"keypoints":{"nose":[10,20,0.9],"left_hip":[5,50]}})
        self.assertEqual(p.point("nose"),(10.0,20.0)); self.assertEqual(p.get("left_hip").confidence,1.0)
    def test_copy_is_independent(self):
        p=standing_pose(); q=p.copy(); q.require("nose").x=0
        self.assertNotEqual(p.point("nose")[0],0)
    def test_mean_confidence(self): self.assertAlmostEqual(standing_pose(confidence=0.8).mean_confidence(),0.8)
    def test_bbox_and_center(self):
        p=standing_pose(); b=p.bbox(); self.assertLess(b[0],b[2]); self.assertLess(b[1],b[3])
    def test_keypoint_dict(self):
        k=Keypoint.from_dict(Keypoint("nose",1,2,0.5).to_dict()); self.assertEqual(k.confidence,0.5)

class SkeletonTests(unittest.TestCase):
    def test_coco_len(self): self.assertEqual(len(get_skeleton("coco")),17)
    def test_compact_len(self): self.assertEqual(len(get_skeleton("compact")),13)
    def test_unknown_skeleton(self):
        with self.assertRaises(ValueError): get_skeleton("nope")
    def test_available(self): self.assertIn("coco",available_skeletons())
    def test_neighbors(self): self.assertIn("left_elbow",get_skeleton().neighbors("left_shoulder"))
    def test_flip_name(self):
        self.assertEqual(flip_name("left_wrist"),"right_wrist")
        self.assertEqual(flip_name("nose"),"nose")

if __name__=="__main__": unittest.main()
