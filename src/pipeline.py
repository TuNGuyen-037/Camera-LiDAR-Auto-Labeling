from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from .centerpoint import detect
from .data_loader import CAMERAS, CLASS_RANGES, NuScenesMini
from .evaluation import evaluate_pilot
from .geometry import (
    box_corners,
    points_in_box,
    pose_matrix,
    project_box,
    project_points,
    sensor_to_global,
    transform_points,
)


CLASS_NAMES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
CLASS_COLORS = {
    name: tuple(int(channel * 255) for channel in plt_color)
    for name, plt_color in zip(
        CLASS_NAMES,
        (
            (0.12, 0.47, 0.71),
            (1.00, 0.50, 0.05),
            (0.17, 0.63, 0.17),
            (0.84, 0.15, 0.16),
            (0.58, 0.40, 0.74),
            (0.55, 0.34, 0.29),
            (0.89, 0.47, 0.76),
            (0.50, 0.50, 0.50),
            (0.74, 0.74, 0.13),
            (0.09, 0.75, 0.81),
        ),
    )
}


def _synchronize(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _within_detection_range(
    detection: dict[str, Any],
    lidar_record: dict[str, Any],
    dataset: NuScenesMini,
) -> bool:
    sensor_to_ego = pose_matrix(
        dataset.calibrated_sensors[lidar_record["calibrated_sensor_token"]]
    )
    ego_center = transform_points(sensor_to_ego, detection["box"][None, :3])[0]
    return np.linalg.norm(ego_center[:2]) <= CLASS_RANGES[detection["label"]]


def _camera_transform(
    dataset: NuScenesMini,
    sample_token: str,
    camera_name: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    camera_record = dataset.camera_record(sample_token, camera_name)
    lidar_record = dataset.keyframes[sample_token]["LIDAR_TOP"]
    lidar_to_camera = np.linalg.inv(dataset.sensor_transform(camera_record)) @ (
        dataset.sensor_transform(lidar_record)
    )
    intrinsic = np.asarray(
        dataset.calibrated_sensors[camera_record["calibrated_sensor_token"]][
            "camera_intrinsic"
        ],
        dtype=np.float64,
    )
    return camera_record, lidar_to_camera, intrinsic


def _bbox_iou(mask: np.ndarray, box: list[float]) -> float:
    ys, xs = np.where(mask)
    if not len(xs):
        return float("nan")
    mask_box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    x1 = max(mask_box[0], box[0])
    y1 = max(mask_box[1], box[1])
    x2 = min(mask_box[2], box[2])
    y2 = min(mask_box[3], box[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    mask_area = (mask_box[2] - mask_box[0]) * (mask_box[3] - mask_box[1])
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    union = mask_area + box_area - intersection
    return float(intersection / union) if union else 0.0


def _render_camera(
    image: np.ndarray,
    projected_points: np.ndarray,
    point_depths: np.ndarray,
    objects: list[dict[str, Any]],
) -> np.ndarray:
    rendered = image.copy()
    for obj in sorted(objects, key=lambda item: -item["depth"]):
        mask = obj["mask"]
        color = np.asarray(CLASS_COLORS[obj["label"]], dtype=np.float32)
        rendered[mask] = (0.55 * rendered[mask] + 0.45 * color).astype(np.uint8)
    for (u, v), depth in zip(projected_points, point_depths):
        ratio = float(np.clip(depth / 50.0, 0, 1))
        color = (int(255 * (1 - ratio)), 80, int(255 * ratio))
        cv2.circle(rendered, (int(u), int(v)), 2, color, -1)
    for obj in objects:
        color = CLASS_COLORS[obj["label"]]
        for first, second in obj["lines"]:
            first = np.clip(first, -5000, 5000).astype(int)
            second = np.clip(second, -5000, 5000).astype(int)
            cv2.line(
                rendered,
                tuple(first.tolist()),
                tuple(second.tolist()),
                color,
                2,
                cv2.LINE_AA,
            )
        x1, y1 = map(int, obj["box2d"][:2])
        cv2.putText(
            rendered,
            f'{obj["label"]} {obj["score"]:.2f}',
            (x1, max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return rendered


def _render_bev(
    points: np.ndarray,
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    size: int = 900,
    range_m: float = 51.2,
) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)

    def pixels(xy: np.ndarray) -> np.ndarray:
        return (
            np.stack([xy[:, 0] + range_m, range_m - xy[:, 1]], axis=1)
            * size
            / (2 * range_m)
        )

    point_pixels = pixels(points[:, :2]).astype(np.int32)
    valid = (
        (point_pixels >= 0) & (point_pixels < size)
    ).all(axis=1)
    image[point_pixels[valid, 1], point_pixels[valid, 0]] = (150, 150, 150)
    for boxes, is_ground_truth in ((ground_truth, True), (predictions, False)):
        for obj in boxes:
            corners = box_corners(obj["box"])[[0, 4, 6, 2], :2]
            color = (255, 255, 255) if is_ground_truth else CLASS_COLORS[obj["label"]]
            cv2.polylines(
                image,
                [pixels(corners).astype(np.int32)],
                True,
                color,
                1 if is_ground_truth else 2,
            )
            if not is_ground_truth:
                box = obj["box"]
                heading = box[:2] + 0.5 * box[3] * np.array(
                    [np.cos(box[6]), np.sin(box[6])]
                )
                line = pixels(np.stack([box[:2], heading])).astype(np.int32)
                cv2.line(
                    image,
                    tuple(line[0].tolist()),
                    tuple(line[1].tolist()),
                    color,
                    2,
                )
    cv2.putText(
        image,
        "BEV: color = prediction, white = ground truth",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    return image


def run_sequence(
    dataset: NuScenesMini,
    frame_tokens: list[str],
    detector: torch.nn.Module,
    segmenter: Any,
    output_dir: str | Path,
    device: str | torch.device,
    previous_sweeps: int = 9,
    detection_threshold: float = 0.1,
    visualization_threshold: float = 0.3,
    create_video: bool = True,
    review_score_threshold: float = 0.4,
    review_sam_iou_threshold: float = 0.7,
    review_lidar_hit_threshold: float = 0.5,
    pilot_distance_thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    pilot_matching_distance: float = 2.0,
) -> dict[str, Any]:
    from pycocotools import mask as mask_utils

    if not frame_tokens:
        raise ValueError("frame_tokens must contain at least one sample")
    device = torch.device(device)
    output_dir = Path(output_dir)
    frames_dir = output_dir / "frames"
    bev_dir = output_dir / "bev"
    export_dir = output_dir / "export"
    frames_dir.mkdir(parents=True, exist_ok=True)
    bev_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    predictions: dict[str, list[dict[str, Any]]] = {}
    ground_truth: dict[str, list[dict[str, Any]]] = {}
    frame_rows = []
    mask_rows = []
    coco = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": index + 1, "name": name}
            for index, name in enumerate(CLASS_NAMES)
        ],
    }
    video_writer = None
    video_path = output_dir / "sequence.mp4"
    if create_video:
        video_writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            2,
            (1920, 1620),
        )
        if not video_writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {video_path}")

    try:
        for frame_index, sample_token in enumerate(frame_tokens):
            points, keyframe_count = dataset.load_sweeps(
                sample_token, previous_sweeps=previous_sweeps
            )
            lidar_record = dataset.keyframes[sample_token]["LIDAR_TOP"]
            start = _synchronize(device)
            frame_predictions = [
                detection
                for detection in detect(
                    detector,
                    points,
                    device=device,
                    score_threshold=detection_threshold,
                )
                if _within_detection_range(detection, lidar_record, dataset)
            ]
            centerpoint_seconds = _synchronize(device) - start
            predictions[sample_token] = frame_predictions
            ground_truth[sample_token] = dataset.load_ground_truth(sample_token)
            visible = [
                detection
                for detection in frame_predictions
                if detection["score"] >= visualization_threshold
            ]
            keyframe_points = points[:keyframe_count, :3]
            tiles = []
            sam_seconds = 0.0
            mask_count = 0

            for camera_name in CAMERAS:
                camera_record, lidar_to_camera, intrinsic = _camera_transform(
                    dataset, sample_token, camera_name
                )
                image_bgr = cv2.imread(str(dataset.file_path(camera_record)))
                if image_bgr is None:
                    raise OSError(
                        f"Could not read camera image: {dataset.file_path(camera_record)}"
                    )
                image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
                image_height, image_width = image_rgb.shape[:2]
                objects = []
                for detection_id, detection in enumerate(visible):
                    projection = project_box(
                        detection["box"],
                        lidar_to_camera,
                        intrinsic,
                        image_width,
                        image_height,
                    )
                    if projection is None:
                        continue
                    center_depth = transform_points(
                        lidar_to_camera, detection["box"][None, :3]
                    )[0, 2]
                    objects.append(
                        {
                            **detection,
                            "det_id": detection_id,
                            "lines": projection[0],
                            "box2d": projection[1],
                            "depth": float(center_depth),
                        }
                    )
                sam_start = _synchronize(device)
                masks = segmenter.segment(
                    image_rgb,
                    [obj["box2d"] for obj in objects],
                )
                sam_seconds += _synchronize(device) - sam_start
                if len(masks) != len(objects):
                    raise RuntimeError(
                        f"SAM 2 returned {len(masks)} masks for {len(objects)} boxes"
                    )

                point_indices, pixels, depths = project_points(
                    keyframe_points,
                    lidar_to_camera,
                    intrinsic,
                    image_width,
                    image_height,
                )
                image_id = len(coco["images"]) + 1
                coco["images"].append(
                    {
                        "id": image_id,
                        "file_name": camera_record["filename"],
                        "width": image_width,
                        "height": image_height,
                        "frame": frame_index,
                        "camera": camera_name,
                    }
                )
                for obj, (mask, sam_iou) in zip(objects, masks):
                    mask = np.asarray(mask, dtype=bool)
                    if mask.shape != (image_height, image_width):
                        raise ValueError(
                            f"SAM mask shape {mask.shape} does not match image "
                            f"{(image_height, image_width)}"
                        )
                    obj["mask"] = mask
                    points_inside = points_in_box(
                        keyframe_points[point_indices], obj["box"]
                    )
                    lidar_hit = (
                        float(
                            mask[
                                pixels[points_inside, 1],
                                pixels[points_inside, 0],
                            ].mean()
                        )
                        if points_inside.sum() >= 3
                        else float("nan")
                    )
                    area = int(mask.sum())
                    box_iou = _bbox_iou(mask, obj["box2d"])
                    if area:
                        rle = mask_utils.encode(
                            np.asfortranarray(mask.astype(np.uint8))
                        )
                        rle["counts"] = rle["counts"].decode("ascii")
                        x1, y1, x2, y2 = obj["box2d"]
                        coco["annotations"].append(
                            {
                                "id": len(coco["annotations"]) + 1,
                                "image_id": image_id,
                                "category_id": CLASS_NAMES.index(obj["label"]) + 1,
                                "segmentation": rle,
                                "area": area,
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "iscrowd": 0,
                                "score": obj["score"],
                                "sam_iou": float(sam_iou),
                                "box3d_lidar": obj["box"].tolist(),
                                "det_id": obj["det_id"],
                                "needs_review": bool(
                                    obj["score"] < review_score_threshold
                                    or sam_iou < review_sam_iou_threshold
                                    or not math.isfinite(lidar_hit)
                                    or lidar_hit < review_lidar_hit_threshold
                                ),
                            }
                        )
                        mask_count += 1
                    mask_rows.append(
                        {
                            "frame": frame_index,
                            "camera": camera_name,
                            "label": obj["label"],
                            "score": obj["score"],
                            "sam_iou": float(sam_iou),
                            "mask_vs_box_iou": box_iou,
                            "lidar_in_mask": lidar_hit,
                        }
                    )
                rendered = _render_camera(image_rgb, pixels, depths, objects)
                cv2.putText(
                    rendered,
                    f"{camera_name} | frame {frame_index:02d}",
                    (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 0),
                    2,
                )
                tiles.append(cv2.resize(rendered, (640, 360)))

            composite = np.vstack(
                [np.hstack(tiles[:3]), np.hstack(tiles[3:])]
            )
            bev = _render_bev(points, visible, ground_truth[sample_token])
            canvas = np.zeros((1620, 1920, 3), dtype=np.uint8)
            canvas[:720] = composite
            canvas[720:, 510:1410] = bev
            frame_path = frames_dir / f"{frame_index:03d}.jpg"
            written = cv2.imwrite(
                str(frame_path),
                cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
            )
            if not written:
                raise OSError(f"Could not write rendered frame: {frame_path}")
            written = cv2.imwrite(
                str(bev_dir / f"{frame_index:03d}.png"),
                cv2.cvtColor(bev, cv2.COLOR_RGB2BGR),
            )
            if not written:
                raise OSError(f"Could not write BEV frame {frame_index}")
            if video_writer is not None:
                video_writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
            frame_rows.append(
                {
                    "frame": frame_index,
                    "token": sample_token,
                    "points": len(points),
                    "ground_truth": len(ground_truth[sample_token]),
                    "predictions": len(visible),
                    "masks": mask_count,
                    "centerpoint_seconds": centerpoint_seconds,
                    "sam2_seconds": sam_seconds,
                }
            )
    finally:
        if video_writer is not None:
            video_writer.release()

    boxes_json = {
        token: [
            {**detection, "box": detection["box"].tolist()}
            for detection in detections
            if detection["score"] >= visualization_threshold
        ]
        for token, detections in predictions.items()
    }
    (export_dir / "instances_2d_coco.json").write_text(
        json.dumps(coco), encoding="utf-8"
    )
    (export_dir / "boxes_3d_lidar.json").write_text(
        json.dumps(boxes_json), encoding="utf-8"
    )

    frame_table = pd.DataFrame(
        frame_rows,
        columns=(
            "frame",
            "token",
            "points",
            "ground_truth",
            "predictions",
            "masks",
            "centerpoint_seconds",
            "sam2_seconds",
        ),
    )
    mask_table = pd.DataFrame(
        mask_rows,
        columns=(
            "frame",
            "camera",
            "label",
            "score",
            "sam_iou",
            "mask_vs_box_iou",
            "lidar_in_mask",
        ),
    )
    frame_table.to_csv(output_dir / "frame_summary.csv", index=False)
    mask_table.to_csv(output_dir / "mask_metrics.csv", index=False)
    evaluation_rows = evaluate_pilot(
        predictions,
        ground_truth,
        frame_tokens,
        list(CLASS_NAMES),
        distance_thresholds=pilot_distance_thresholds,
        matching_distance=pilot_matching_distance,
        score_threshold=visualization_threshold,
    )
    pd.DataFrame(evaluation_rows).to_csv(
        output_dir / "pilot_detection_metrics.csv", index=False
    )
    return {
        "predictions": predictions,
        "ground_truth": ground_truth,
        "frame_summary": frame_table,
        "mask_metrics": mask_table,
        "pilot_metrics": pd.DataFrame(evaluation_rows),
        "coco": coco,
        "video_path": video_path if create_video else None,
    }
