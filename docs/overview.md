# Architecture Overview

Pose Estimation Lab is layered so each subsystem can be used alone:

1. **Primitives** — `geometry` (vectors/angles) and `skeleton` (topologies).
2. **Data model** — `models.Pose` / `models.Keypoint`, plain dataclasses with
   dict round-tripping. Image coordinates: x right, y down.
3. **Transforms** — `normalization` (centering, scaling, flipping, Procrustes),
   `augmentation` (seeded, deterministic), `filtering` (temporal smoothing).
4. **Analysis** — `biomechanics` (joint angles, symmetry, trunk lean),
   `classification` (transparent geometric rules, no learned weights),
   `sequence` (kinematics over pose streams).
5. **Evaluation** — `metrics` implements MPJPE, Procrustes MPJPE, PCK and
   COCO OKS exactly as defined in `docs/metrics.md`.
6. **IO & output** — `dataset` (JSON/COCO/CSV), `persistence` (pose store),
   `validation`, `reporting` (dict/Markdown/JSON), `visualization`
   (ASCII/SVG, zero dependencies).
7. **Interfaces** — `api.PoseLab` facade and the `cli` module
   (`python -m pose_lab ...`).

Design rules: standard library only; deterministic behavior (all randomness
is seeded); functions never mutate their input pose — transforms return
copies; validation returns structured issue lists instead of raising, with
`assert_valid_pose` available when raising is preferred.
