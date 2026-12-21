"""Runnable demo: classify, measure, compare, and render demo poses."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_lab import PoseLab, standing_pose
from pose_lab.augmentation import augment

def main():
    lab = PoseLab()
    for pose in lab.demo_poses():
        angles = lab.angles(pose)
        print(f"{pose.pose_id:14s} -> {lab.classify(pose):12s} "
              f"left_knee={angles['left_knee']:.1f} deg  grade={lab.analyze(pose)['quality_grade']}")
    noisy = augment(standing_pose(), seed=42)
    print("\naugmented vs original:", lab.compare(noisy, standing_pose()))
    print("\n" + lab.render_ascii(standing_pose()))
    print("\n" + lab.markdown_report(standing_pose()))

if __name__ == "__main__":
    main()
