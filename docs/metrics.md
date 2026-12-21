# Metric Definitions

- **MPJPE** — mean Euclidean distance between predicted and ground-truth
  joints over shared keypoints, in input units (pixels).
- **P-MPJPE** — MPJPE after optimal similarity alignment (translation,
  uniform scale, rotation) of the prediction onto the ground truth
  (closed-form 2D Kabsch / Procrustes).
- **PCK@α** — fraction of keypoints whose error is within `α × normalizer`.
  The default normalizer is the ground-truth bounding-box diagonal.
- **OKS** — COCO Object Keypoint Similarity:
  `mean_i exp(-d_i² / (2 · area · σ_i²))` with the standard per-keypoint
  sigmas in `skeleton.COCO_SIGMAS`; area defaults to the ground-truth
  bounding-box area. OKS is 1.0 for a perfect prediction and decays
  smoothly with error, with stricter falloff for precise joints (eyes)
  than for coarse ones (hips).
- **Symmetry score** — mean min/max ratio of left vs right limb segment
  lengths; 1.0 is perfectly symmetric.
- **Motion energy** — sum over keypoints of mean speed across a sequence.
- **Smoothness** — mean absolute change in keypoint speed (jerk proxy);
  lower is smoother.
