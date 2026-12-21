# Pose Estimation Lab

A dependency-free Python laboratory for human pose estimation data: keypoint
geometry, skeleton topologies, normalization, temporal filtering, evaluation
metrics (MPJPE / PCK / OKS), biomechanics, rule-based pose classification,
sequence kinematics, augmentation, dataset IO (native JSON, COCO, CSV),
validation, reporting, persistence, and ASCII/SVG visualization.

Everything runs on the **Python 3.10+ standard library only** — no downloads,
no native extensions, no network access required.

## Quick start

```bash
cd project47-pose-estimation-lab
PYTHONPATH=src python3 -m pose_lab demo
PYTHONPATH=src python3 -m pose_lab analyze examples/sample_pose.json
PYTHONPATH=src python3 -m pose_lab classify examples/sample_pose.json
PYTHONPATH=src python3 -m pose_lab compare examples/sample_pose.json examples/sample_pose.json
PYTHONPATH=src python3 -m pose_lab render examples/sample_pose.json
PYTHONPATH=src python3 examples/demo.py
```

## Library use

```python
from pose_lab import PoseLab, standing_pose

lab = PoseLab()
pose = standing_pose()
print(lab.classify(pose))          # "standing"
print(lab.angles(pose)["left_knee"])
report = lab.analyze(pose)         # structured dict
print(lab.markdown_report(pose))
print(lab.compare(pose, pose))     # mpjpe 0.0, oks 1.0
```

Poses can also be plain dicts (`{"keypoints": {"nose": [320, 60], ...}}`);
the `PoseLab` facade coerces them automatically.

## Subsystems

| Module | Responsibility |
|---|---|
| `geometry` | vectors, distances, angles, bounding boxes, rotation |
| `skeleton` | COCO-17 and compact topologies, edges, OKS sigmas, joint triplets |
| `models` | `Keypoint`, `Pose`, synthetic pose factories |
| `normalization` | hip-centering, torso scaling, flipping, Procrustes alignment |
| `filtering` | moving average, EMA, median, Kalman-1D, One-Euro filter |
| `metrics` | MPJPE, P-MPJPE, PCK, OKS, dataset-level aggregation |
| `biomechanics` | joint angles, limb lengths, symmetry, trunk lean, ROM |
| `classification` | standing / sitting / crouching / arms-raised / T-pose rules |
| `sequence` | trajectories, velocity, smoothness, interpolation, motion energy |
| `augmentation` | rotation, noise, occlusion, combined deterministic augmentation |
| `dataset` | native JSON, COCO annotations, CSV import/export, stats |
| `validation` | structured issue lists, quality grading |
| `reporting` | analysis dicts, Markdown and JSON reports |
| `persistence` | JSON-file pose store with CRUD and label search |
| `visualization` | ASCII skeleton canvas, SVG rendering, keypoint tables |
| `api` | `PoseLab` facade over every subsystem |
| `cli` | `pose-lab` command-line interface |

## Pose file format

```json
{
  "pose_id": "frame-001",
  "label": "standing",
  "image_width": 640,
  "image_height": 480,
  "keypoints": [
    {"name": "nose", "x": 320, "y": 60, "confidence": 0.99},
    {"name": "left_shoulder", "x": 280, "y": 110, "confidence": 0.97}
  ]
}
```

Coordinates use image convention: `x` grows right, `y` grows **down**.
See `docs/formats.md` for COCO and CSV layouts.

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Docs

- `docs/overview.md` — architecture and design notes
- `docs/api.md` — public API reference
- `docs/formats.md` — file formats
- `docs/metrics.md` — metric definitions

## Author

Ammar Abdel Fattah (عمار عبد الفتاح) — AI Engineer

## License

MIT — see `LICENSE`.


---

## 🖼️ Project Snapshot

![Pose Estimation Lab cover](https://capsule-render.vercel.app/api?type=waving&color=0:42275a,100:734b6d&height=160&section=header&text=Pose%20Estimation%20Lab&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Pose Estimation Lab repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=pose-estimation-lab&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)
