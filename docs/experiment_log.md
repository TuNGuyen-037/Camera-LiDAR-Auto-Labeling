
# Experiment log

Runs are recorded here only when their configuration and reported outputs can be identified. The Kaggle reference run below was pasted into the project discussion; its execution date and notebook revision were not included, so it is a reference result rather than a verified repository run.

## Kaggle reference: nuScenes-mini scene-0103

| Field | Value |
|---|---|
| Dataset | `aadimator/nuscenes-mini`, scene `scene-0103` |
| Sequence | 40 consecutive keyframes, starting at frame 0 |
| LiDAR | 9 prior sweeps plus current keyframe |
| Detector | PyTorch CenterPoint-Pillar port with official MMDetection3D checkpoint |
| Segmenter | `facebook/sam2.1-hiera-small`, box prompt, chunk size 32 |
| Hardware | Kaggle Tesla T4 |
| Thresholds | Detector decode 0.1; visualization/SAM 0.3 |
| Output | COCO instance masks, LiDAR-frame 3D boxes, frame visualizations/video, CSV metrics |
| Execution date / code revision | Not present in the supplied run output |

Reported sequence averages:

| Metric | Mean |
|---|---:|
| LiDAR points per frame (10 sweeps) | 267,710 |
| Ground-truth objects per frame | 37.2 |
| Visible detections per frame | 51.7 |
| Masks per frame across cameras | 63.1 |
| CenterPoint time per frame | 0.192 s |
| SAM 2 time per frame | 0.899 s |
| Exploratory 3D center-distance mAP | 0.390 |

The result excerpt is preserved in [`results_analysis.md`](results_analysis.md). Re-run from a versioned notebook before treating it as a reproducible experiment.

## Run record template

For each new run, append:

| Field | Value |
|---|---|
| Date / code revision | |
| Dataset version and scene/frame range | |
| Checkpoint and model identifiers | |
| Configuration | |
| Hardware / software versions | |
| Runtime and peak memory | |
| Output location | |
| Results and known caveats | |
