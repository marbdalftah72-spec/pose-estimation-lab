import sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_lab.models import standing_pose, t_pose
from pose_lab.dataset import (save_poses_json, load_poses_json, save_pose_json, load_pose_json,
    to_coco_annotation, from_coco_annotation, export_coco, export_csv, import_csv, dataset_stats)
from pose_lab.persistence import PoseStore
from pose_lab.reporting import pose_report, sequence_report, comparison_report, markdown_report, json_report
from pose_lab.visualization import ascii_render, svg_render, keypoint_table
import json

class DatasetTests(unittest.TestCase):
    def setUp(self): self.tmp=tempfile.TemporaryDirectory(); self.dir=Path(self.tmp.name)
    def tearDown(self): self.tmp.cleanup()
    def test_json_dataset_roundtrip(self):
        path=self.dir/"poses.json"; save_poses_json([standing_pose(),t_pose()],path)
        loaded=load_poses_json(path); self.assertEqual(len(loaded),2)
        self.assertEqual(loaded[0].point("nose"),standing_pose().point("nose"))
    def test_single_pose_roundtrip(self):
        path=self.dir/"one.json"; save_pose_json(standing_pose(),path)
        self.assertEqual(load_pose_json(path).pose_id,"standing-1")
    def test_coco_annotation_shape(self):
        ann=to_coco_annotation(standing_pose())
        self.assertEqual(len(ann["keypoints"]),51); self.assertEqual(ann["num_keypoints"],17)
    def test_coco_roundtrip(self):
        p=from_coco_annotation(to_coco_annotation(standing_pose()))
        self.assertEqual(len(p),17)
        self.assertAlmostEqual(p.point("nose")[0],320.0)
    def test_export_coco_file(self):
        path=self.dir/"coco.json"; export_coco([standing_pose()],path)
        data=json.loads(path.read_text()); self.assertEqual(len(data["annotations"]),1)
    def test_csv_roundtrip(self):
        path=self.dir/"poses.csv"; export_csv([standing_pose(),t_pose()],path)
        loaded=import_csv(path); self.assertEqual(len(loaded),2); self.assertEqual(len(loaded[0]),17)
    def test_dataset_stats(self):
        s=dataset_stats([standing_pose(),t_pose()])
        self.assertEqual(s["count"],2); self.assertEqual(s["keypoints_per_pose"],17.0)
    def test_empty_stats(self): self.assertEqual(dataset_stats([])["count"],0)

class StoreTests(unittest.TestCase):
    def setUp(self): self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/"store.json"
    def tearDown(self): self.tmp.cleanup()
    def test_crud_and_persistence(self):
        store=PoseStore(self.path); store.add(standing_pose()); store.add(t_pose()); store.save()
        reopened=PoseStore(self.path); self.assertEqual(len(reopened),2)
        self.assertIn("standing-1",reopened)
        reopened.delete("standing-1"); self.assertEqual(len(reopened),1)
    def test_duplicate_rejected(self):
        store=PoseStore(self.path); store.add(standing_pose())
        with self.assertRaises(ValueError): store.add(standing_pose())
    def test_find_by_label(self):
        store=PoseStore(self.path); store.add(standing_pose()); store.add(t_pose())
        self.assertEqual(len(store.find_by_label("t_pose")),1)
        self.assertEqual(store.labels()["standing"],1)
    def test_missing_get(self):
        with self.assertRaises(KeyError): PoseStore(self.path).get("nope")

class ReportingTests(unittest.TestCase):
    def test_pose_report_fields(self):
        r=pose_report(standing_pose())
        self.assertEqual(r["classification"],"standing"); self.assertEqual(r["validation_issues"],[])
        self.assertIn("left_knee",r["joint_angles_deg"])
    def test_sequence_report(self):
        r=sequence_report([standing_pose(),t_pose()]); self.assertEqual(r["count"],2)
    def test_comparison_report(self):
        r=comparison_report(standing_pose(),standing_pose())
        self.assertEqual(r["mpjpe"],0.0); self.assertEqual(r["oks"],1.0)
    def test_markdown_report(self):
        md=markdown_report(standing_pose())
        self.assertIn("# Pose Report",md); self.assertIn("left_knee",md)
    def test_json_report_parses(self):
        self.assertEqual(json.loads(json_report(standing_pose()))["pose_id"],"standing-1")
    def test_ascii_render(self):
        art=ascii_render(standing_pose()); self.assertIn("o",art); self.assertIn("*",art)
    def test_svg_render(self):
        svg=svg_render(standing_pose()); self.assertTrue(svg.startswith("<svg")); self.assertIn("<circle",svg)
    def test_keypoint_table(self):
        self.assertIn("nose,320.00,60.00",keypoint_table(standing_pose()))

if __name__=="__main__": unittest.main()
