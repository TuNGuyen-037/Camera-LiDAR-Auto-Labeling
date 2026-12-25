from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np


def match_by_center_distance(
    predictions: dict[str, list[dict[str, Any]]],
    ground_truth: dict[str, list[dict[str, Any]]],
    frame_tokens: Iterable[str],
    class_name: str,
    max_distance: float = 2.0,
    min_score: float = 0.0,
) -> tuple[np.ndarray, list[tuple[dict[str, Any], dict[str, Any], float]]]:
    ordered_predictions = sorted(
        (
            (float(detection["score"]), token, detection)
            for token in frame_tokens
            for detection in predictions[token]
            if detection["label"] == class_name and detection["score"] >= min_score
        ),
        key=lambda item: -item[0],
    )
    matched: set[tuple[str, int]] = set()
    true_positives = []
    pairs = []
    for _, token, detection in ordered_predictions:
        closest_index = None
        closest_distance = max_distance
        for index, target in enumerate(ground_truth[token]):
            if target["label"] != class_name or (token, index) in matched:
                continue
            distance = float(np.linalg.norm(detection["box"][:2] - target["box"][:2]))
            if distance < closest_distance:
                closest_index = index
                closest_distance = distance
        true_positives.append(closest_index is not None)
        if closest_index is not None:
            matched.add((token, closest_index))
            pairs.append(
                (detection, ground_truth[token][closest_index], closest_distance)
            )
    return np.asarray(true_positives, dtype=bool), pairs


def average_precision_101(true_positives: np.ndarray, ground_truth_count: int) -> float:
    if ground_truth_count <= 0 or not len(true_positives) or not true_positives.any():
        return 0.0
    cumulative = np.cumsum(true_positives)
    precision = cumulative / np.arange(1, len(true_positives) + 1)
    recall = cumulative / ground_truth_count
    interpolated = np.interp(
        np.linspace(0, 1, 101), recall, precision, right=0
    )[11:]
    return float(np.clip(interpolated - 0.1, 0, None).mean() / 0.9)


def evaluate_pilot(
    predictions: dict[str, list[dict[str, Any]]],
    ground_truth: dict[str, list[dict[str, Any]]],
    frame_tokens: list[str],
    class_names: list[str],
    distance_thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    matching_distance: float = 2.0,
    score_threshold: float = 0.3,
) -> list[dict[str, Any]]:
    """Compute exploratory center-distance metrics; not the official nuScenes metric."""
    rows = []
    for class_name in class_names:
        target_count = sum(
            target["label"] == class_name
            for token in frame_tokens
            for target in ground_truth[token]
        )
        if target_count == 0:
            continue
        aps = {}
        for distance in distance_thresholds:
            true_positives, _ = match_by_center_distance(
                predictions, ground_truth, frame_tokens, class_name, distance
            )
            aps[f"AP@{distance:g}m_exploratory"] = average_precision_101(
                true_positives, target_count
            )
        true_positives, pairs = match_by_center_distance(
            predictions,
            ground_truth,
            frame_tokens,
            class_name,
            max_distance=matching_distance,
            min_score=score_threshold,
        )
        precision = (
            float(true_positives.sum() / len(true_positives))
            if len(true_positives)
            else 0.0
        )
        recall = float(true_positives.sum() / target_count)
        rows.append(
            {
                "class": class_name,
                "GT": target_count,
                **aps,
                f"precision@{matching_distance:g}m": precision,
                f"recall@{matching_distance:g}m": recall,
                f"F1@{matching_distance:g}m": (
                    2 * precision * recall / (precision + recall)
                    if precision + recall
                    else 0.0
                ),
                "ATE_m": (
                    float(np.mean([distance for _, _, distance in pairs]))
                    if pairs
                    else np.nan
                ),
            }
        )
    return rows
