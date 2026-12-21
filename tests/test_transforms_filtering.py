import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_lab.models import standing_pose
from pose_lab.normalization import (normalize_pose, flip_horizontal, translate_pose,
    scale_pose, to_relative, to_pixels, torso_length, hip_center, procrustes_align)
from pose_lab.filtering import (moving_average, exponential_smoothing, median_filter,
    OneEuroFilter, smooth_pose_sequence, kalman_1d)
from pose_lab.augmentation import (rotate_pose, add_gaussian_noise, occlude_keypoints,
    random_occlusion, augment, augment_dataset)

class NormalizationTests(unittest.TestCase):
    def test_normalize_centers_hips(self):
        p=normalize_pose(standing_pose()); cx,cy=hip_center(p)
        self.assertAlmostEqual(cx,0.0,places=9); self.assertAlmostEqual(cy,0.0,places=9)
    def test_normalize_torso_unit(self):
        self.assertAlmostEqual(torso_length(normalize_pose(standing_pose())),1.0,places=9)
    def test_normalize_bad_mode(self):
        with self.assertRaises(ValueError): normalize_pose(standing_pose(),"bogus")
    def test_flip_swaps_names(self):
        p=standing_pose(); f=flip_horizontal(p)
        self.assertAlmostEqual(f.point("left_wrist")[0],640-p.point("right_wrist")[0])
    def test_flip_twice_identity(self):
        p=standing_pose(); f=flip_horizontal(flip_horizontal(p))
        self.assertAlmostEqual(f.point("left_wrist")[0],p.point("left_wrist")[0])
    def test_translate(self):
        p=translate_pose(standing_pose(),10,-5)
        self.assertEqual(p.point("nose"),(330.0,55.0))
    def test_scale_bad_factor(self):
        with self.assertRaises(ValueError): scale_pose(standing_pose(),0)
    def test_relative_roundtrip(self):
        p=standing_pose(); q=to_pixels(to_relative(p))
        self.assertAlmostEqual(q.point("nose")[0],p.point("nose")[0])
    def test_procrustes_recovers_transform(self):
        p=standing_pose(); moved=translate_pose(scale_pose(p,2.0),100,50)
        aligned=procrustes_align(moved,p)
        self.assertAlmostEqual(aligned.point("nose")[0],p.point("nose")[0],places=6)
        self.assertAlmostEqual(aligned.point("nose")[1],p.point("nose")[1],places=6)

class FilteringTests(unittest.TestCase):
    def test_moving_average(self): self.assertEqual(moving_average([1,2,3],2),[1.0,1.5,2.5])
    def test_ema(self): self.assertEqual(exponential_smoothing([0,10],0.5),[0,5.0])
    def test_ema_bad_alpha(self):
        with self.assertRaises(ValueError): exponential_smoothing([1],0)
    def test_median_removes_spike(self): self.assertEqual(median_filter([1,100,2],3)[1],2)
    def test_median_even_window(self):
        with self.assertRaises(ValueError): median_filter([1,2],2)
    def test_one_euro_smooths(self):
        f=OneEuroFilter(min_cutoff=1.0)
        out=[f(x,t/30) for t,x in enumerate([0,0,10,10,10])]
        self.assertLess(out[2],10); self.assertGreater(out[-1],out[2])
    def test_one_euro_bad_time(self):
        f=OneEuroFilter(); f(1,1.0)
        with self.assertRaises(ValueError): f(2,1.0)
    def test_smooth_sequence(self):
        a=standing_pose(); b=translate_pose(standing_pose(),100,0)
        out=smooth_pose_sequence([a,b],alpha=0.5)
        self.assertAlmostEqual(out[1].point("nose")[0],370.0)
    def test_kalman_converges(self):
        out=kalman_1d([0]+[10]*30); self.assertGreater(out[-1],9.0)

class AugmentationTests(unittest.TestCase):
    def test_rotate_360(self):
        p=standing_pose(); r=rotate_pose(p,360)
        self.assertAlmostEqual(r.point("nose")[0],p.point("nose")[0],places=6)
    def test_noise_deterministic(self):
        a=add_gaussian_noise(standing_pose(),2.0,seed=7)
        b=add_gaussian_noise(standing_pose(),2.0,seed=7)
        self.assertEqual(a.point("nose"),b.point("nose"))
    def test_occlude(self):
        p=occlude_keypoints(standing_pose(),["nose"])
        self.assertFalse(p.get("nose").visible); self.assertEqual(p.get("nose").confidence,0.0)
    def test_random_occlusion_count(self):
        p=random_occlusion(standing_pose(),3,seed=1)
        self.assertEqual(sum(1 for k in p if not k.visible),3)
    def test_augment_keeps_keypoints(self): self.assertEqual(len(augment(standing_pose(),seed=3)),17)
    def test_augment_dataset_size(self):
        self.assertEqual(len(augment_dataset([standing_pose()]*2,copies=2)),6)

if __name__=="__main__": unittest.main()
