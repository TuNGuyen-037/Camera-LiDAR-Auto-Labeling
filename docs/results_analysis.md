
# Reference-run analysis

## Provenance

This is a transcription of the Kaggle output pasted by the project owner, for 40 consecutive frames of nuScenes-mini `scene-0103`. The run used a Tesla T4, 10 LiDAR sweeps, CenterPoint-Pillar and `facebook/sam2.1-hiera-small`. The original notebook revision, execution date, and downloadable raw outputs were not provided; reproduce the run before using these figures as project findings.

## Exploratory 3D detection metrics

The reference reports a custom greedy match by same-class BEV center distance and an interpolated 101-point AP calculation, over one scene only. It is not the official nuScenes evaluator and is not nuScenes mAP/NDS.

| Class | GT | AP@0.5m | AP@1m | AP@2m | AP@4m | Mean AP |
|---|---:|---:|---:|---:|---:|---:|
| Car | 730 | 0.689 | 0.853 | 0.910 | 0.921 | 0.843 |
| Truck | 16 | 0.007 | 0.018 | 0.049 | 0.049 | 0.031 |
| Motorcycle | 17 | 0.039 | 0.045 | 0.045 | 0.092 | 0.055 |
| Bicycle | 21 | 0.415 | 0.544 | 0.544 | 0.544 | 0.511 |
| Pedestrian | 670 | 0.876 | 0.887 | 0.891 | 0.915 | 0.892 |
| Traffic cone | 35 | 0.009 | 0.009 | 0.010 | 0.011 | 0.010 |

The reported mean across the six classes with ground truth is 0.390. The uneven class counts make this a weak estimate for rare classes. Other classes are omitted from this table because this scene had no ground-truth examples for them.

## Runtime and masks

Across 40 frames, the pasted output reports mean CenterPoint time of 0.192 s/frame and mean SAM 2 time of 0.899 s/frame. SAM 2 produced 63.1 masks per frame on average across the six cameras. These are single-run timings; warm-up, I/O, peak memory, and timing methodology were not recorded.

The reference output lists camera-level SAM predicted IoUs from 0.741 to 0.788, mask-box bounding-box IoUs from 0.670 to 0.709, and LiDAR-in-mask consistency values from 0.662 to 0.848. It does not report an overall aggregation method, so no cross-camera mean is inferred here. None of these is a mask ground-truth metric: nuScenes-mini has no corresponding 2D instance-mask labels. LiDAR consistency also depends on calibration, visibility, occlusion and point density.

## Interpretation and next checks

- The car and pedestrian pilot scores are promising for this particular scene, but do not establish validation performance.
- Rare-class AP is unstable with only 16–35 ground-truth objects; inspect false positives and per-distance behavior.
- The current matching metric measures center distance, not full 3D box overlap. Use the official nuScenes evaluation for final detection claims.
- Confirm that the standalone PyTorch model loads the intended checkpoint strictly and that sweep voxelization reproduces the MMDetection3D pillar02 input convention.
- Reproduce runtime with warm-up excluded and report GPU, software/model revisions, throughput and peak memory.
- Review `needs_review` examples manually; predicted SAM IoU is a confidence signal, not proof that a mask is correct.
