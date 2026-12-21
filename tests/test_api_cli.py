import contextlib, io, json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_lab import PoseLab, standing_pose
from pose_lab.cli import main
from pose_lab.dataset import save_pose_json

class ApiTests(unittest.TestCase):
    def setUp(self): self.lab=PoseLab()
    def test_classify(self): self.assertEqual(self.lab.classify(standing_pose()),"standing")
    def test_classify_dict_input(self):
        d={"keypoints":{k.name:[k.x,k.y] for k in standing_pose()}}
        self.assertEqual(self.lab.classify(d),"standing")
    def test_analyze(self): self.assertEqual(self.lab.analyze(standing_pose())["quality_grade"],"A")
    def test_compare_identical(self):
        r=self.lab.compare(standing_pose(),standing_pose()); self.assertEqual(r["oks"],1.0)
    def test_normalize_and_flip(self):
        self.assertEqual(len(self.lab.normalize(standing_pose())),17)
        self.assertEqual(len(self.lab.flip(standing_pose())),17)
    def test_demo_poses(self):
        labels=[self.lab.classify(p) for p in PoseLab.demo_poses()]
        self.assertEqual(labels,["standing","arms_raised","t_pose","sitting"])
    def test_analyze_sequence(self):
        poses=PoseLab.demo_poses()
        for i,p in enumerate(poses): p.timestamp=float(i)
        r=self.lab.analyze_sequence(poses); self.assertEqual(r["count"],4)
    def test_smooth_and_rom(self):
        poses=PoseLab.demo_poses()
        self.assertEqual(len(self.lab.smooth_sequence(poses)),4)
        self.assertIn("range",self.lab.range_of_motion(poses,"left_knee"))
    def test_store_via_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            lab=PoseLab(store_path=str(Path(tmp)/"s.json"))
            self.assertEqual(lab.store_pose(standing_pose()),"standing-1")
            self.assertEqual(len(lab.store),1)
    def test_store_not_configured(self):
        with self.assertRaises(RuntimeError): self.lab.store_pose(standing_pose())

class CliTests(unittest.TestCase):
    def run_cli(self,argv):
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf): code=main(argv)
        return code,buf.getvalue()
    def test_demo(self):
        code,out=self.run_cli(["demo"]); self.assertEqual(code,0); self.assertIn("standing",out)
    def test_analyze_and_classify_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/"pose.json"); save_pose_json(standing_pose(),path)
            code,out=self.run_cli(["classify",path]); self.assertEqual((code,out.strip()),(0,"standing"))
            code,out=self.run_cli(["analyze",path])
            self.assertEqual(code,0); self.assertEqual(json.loads(out)["pose_id"],"standing-1")
            code,out=self.run_cli(["validate",path]); self.assertEqual(out.strip(),"valid")
            code,out=self.run_cli(["compare",path,path]); self.assertEqual(json.loads(out)["mpjpe"],0.0)
            code,out=self.run_cli(["angles",path]); self.assertIn("left_knee",out)
            code,out=self.run_cli(["render",path]); self.assertIn("o",out)
            code,out=self.run_cli(["report",path]); self.assertIn("# Pose Report",out)
    def test_missing_file_exit_code(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["analyze","/nonexistent/pose.json"]),2)

if __name__=="__main__": unittest.main()
