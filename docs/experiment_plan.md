
# Experiment plan

## Objective

Validate the pipeline from multi-sweep LiDAR through CenterPoint-Pillar detection, six-camera box projection, SAM 2.1 box-prompt masks, export, and human review. The first 40 consecutive nuScenes-mini keyframes are a smoke/pilot evaluation. They do not replace the planned nuScenes validation experiment.

## Inputs and fixed settings

- Dataset tables and sensor files: `configs/dataset_config.yaml`.
- Model and run thresholds: `configs/experiment_config.yaml` and `configs/sam2_config.yaml`.
- Initial sequence: `scene-0103`, frames 0–39.
- LiDAR input: current keyframe plus nine previous sweeps, ego-motion compensated into the current LiDAR frame.
- Cameras: all six nuScenes surround cameras.
- Use the official CenterPoint-Pillar checkpoint URL recorded in experiment configuration; load with strict state-dictionary matching.
- SAM 2.1 Small uses projected 2D boxes as prompts. No Grounding DINO or SAM 3 comparison is in the current scope.

## Run order

1. Run `notebooks/00_environment_setup.ipynb` with Kaggle Internet enabled and a GPU accelerator.
2. Run `notebooks/01_nuscenes_data_exploration.ipynb`; verify scene length, files, camera calibration and LiDAR records.
3. Run `notebooks/02_centerpoint_sam2_pipeline.ipynb` from top to bottom. It downloads the checkpoint only if absent, constructs CenterPoint and SAM 2.1, runs the configured frames and saves exports under the configured output directory.
4. Inspect sampled camera composites and the `needs_review` flags. Investigate invalid projections, empty masks, sparse LiDAR hits, and high-confidence false positives.
5. Record the run configuration, model/library revisions and outputs in `experiment_log.md`.
6. After the pilot is stable, run the official nuScenes evaluation on the preselected validation scenes. Do not tune thresholds on validation scenes.

## Pilot outputs

- `frames/`: six-camera composite for each processed frame.
- `bev/`: BEV LiDAR view with CenterPoint predictions and ground-truth boxes.
- `sequence.mp4`: visualization video (not an evaluation artifact).
- `export/instances_2d_coco.json`: camera masks and review metadata.
- `export/boxes_3d_lidar.json`: CenterPoint boxes in the current LiDAR frame.
- `frame_summary.csv`, `mask_metrics.csv`: runtime and mask/box/LiDAR consistency.
- `pilot_detection_metrics.csv`: exploratory center-distance metrics for the mini scene.

## Evaluation rules

- The pilot center-distance AP and precision/recall are project diagnostics, not official nuScenes mAP or NDS.
- The mini dataset has no 2D mask ground truth. SAM's predicted IoU and mask-vs-box/LiDAR consistency are not ground-truth mask IoU.
- Keep object filtering, distance thresholds, and score thresholds in versioned configuration.
- Report class and distance breakdowns, failures, missing predictions and runtime; do not report only an aggregate score.
- Use the official nuScenes evaluator for final 3D metrics. Keep its inputs, version, and configuration with the run.

## Human timing study

Use 20 frames with two participants. One participant labels from scratch while the other corrects auto-labels, then switch roles. A participant must not process the same frame twice. Record per-frame start/end time and correction types. Treat results as preliminary because of the small participant and frame counts.
