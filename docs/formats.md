# File Formats

## Native pose JSON

Single pose: an object with `pose_id`, `label`, `timestamp`, `image_width`,
`image_height`, and `keypoints` (list of `{name, x, y, confidence, z,
visible}`). A compact form is also accepted on load:
`{"keypoints": {"nose": [320, 60, 0.99]}}`.

Dataset JSON wraps poses: `{"format": "pose-lab/1", "poses": [...]}`.

## COCO annotations

`dataset.to_coco_annotation(pose)` emits the standard COCO keypoint layout:
a flat `[x, y, v, ...]` array in COCO-17 order where `v` is 0 (absent),
1 (occluded/low confidence) or 2 (visible), plus `bbox` as `[x, y, w, h]`,
`area`, and `num_keypoints`. `from_coco_annotation` reverses it.
`export_coco` writes a full `images/annotations/categories` document.

## CSV

One row per keypoint:
`pose_id,label,timestamp,keypoint,x,y,confidence,visible`.
`import_csv` regroups rows into poses.

## Pose store

`persistence.PoseStore` keeps `{"format": "pose-lab/store-1", "poses": [...]}`
in a single JSON file with add/get/delete/list/find-by-label operations.
