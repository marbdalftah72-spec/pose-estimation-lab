# API Reference

## PoseLab facade (`pose_lab.api`)

```python
from pose_lab import PoseLab
lab = PoseLab(store_path="poses.json")   # store optional
```

| Method | Returns |
|---|---|
| `analyze(pose)` | full report dict (classification, angles, symmetry, issues) |
| `classify(pose)` | label string |
| `angles(pose)` | `{joint: degrees}` |
| `validate(pose, require_all=False)` | list of issue strings |
| `normalize(pose, mode="torso")` | hip-centered, scaled `Pose` copy |
| `flip(pose)` | mirrored `Pose` with left/right names swapped |
| `compare(pred, gt)` | rounded metric report dict |
| `metrics(pred, gt)` | raw metric dict incl. per-keypoint error |
| `augment(pose, seed=0)` | deterministically augmented copy |
| `render_ascii(pose)` / `render_svg(pose)` | visualization strings |
| `markdown_report(pose)` | Markdown report |
| `analyze_sequence(poses)` | counts, dominant label, motion energy |
| `smooth_sequence(poses, alpha=0.5)` | EMA-smoothed poses |
| `range_of_motion(poses, joint)` | min/max/range/mean angle dict |
| `save_dataset(poses, path)` / `load_dataset(path)` | native JSON IO |
| `store_pose(pose)` | persist via the configured store |
| `PoseLab.demo_poses()` | standing / arms-raised / T-pose / sitting |

All pose arguments accept a `Pose` or a plain dict.

## CLI

```
python -m pose_lab demo
python -m pose_lab analyze|classify|angles|validate|render|report <pose.json>
python -m pose_lab compare <pred.json> <ground_truth.json>
```

Exit codes: `0` success, `1` validation issues found, `2` IO/parse error.

## Lower-level modules

Every subsystem module is importable directly, e.g.
`from pose_lab.metrics import oks, pck` or
`from pose_lab.filtering import OneEuroFilter`. See module docstrings.
