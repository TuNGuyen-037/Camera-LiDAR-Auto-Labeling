from __future__ import annotations

from typing import Any

import numpy as np


def quat_to_rotation(quaternion: list[float] | np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm == 0:
        raise ValueError("Quaternion must have non-zero norm")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_matrix(record: dict[str, Any]) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quat_to_rotation(record["rotation"])
    transform[:3, 3] = np.asarray(record["translation"], dtype=np.float64)
    return transform


def sensor_to_global(
    sample_data: dict[str, Any],
    ego_poses: dict[str, dict[str, Any]],
    calibrated_sensors: dict[str, dict[str, Any]],
) -> np.ndarray:
    ego_pose = ego_poses[sample_data["ego_pose_token"]]
    calibration = calibrated_sensors[sample_data["calibrated_sensor_token"]]
    return pose_matrix(ego_pose) @ pose_matrix(calibration)


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("points must have shape (N, >=3)")
    return points[:, :3] @ transform[:3, :3].T + transform[:3, 3]


def box_corners(box: list[float] | np.ndarray) -> np.ndarray:
    x, y, z, length, width, height, yaw = np.asarray(box, dtype=np.float64)[:7]
    local = np.array(
        [
            [sx * length / 2, sy * width / 2, sz * height / 2]
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ],
        dtype=np.float64,
    )
    rotation = np.array(
        [
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1],
        ]
    )
    return local @ rotation.T + np.array([x, y, z])


def points_in_box(points: np.ndarray, box: list[float] | np.ndarray) -> np.ndarray:
    x, y, z, length, width, height, yaw = np.asarray(box, dtype=np.float64)[:7]
    delta = np.asarray(points)[:, :3] - np.array([x, y, z])
    cosine, sine = np.cos(yaw), np.sin(yaw)
    local_x = cosine * delta[:, 0] + sine * delta[:, 1]
    local_y = -sine * delta[:, 0] + cosine * delta[:, 1]
    return (
        (np.abs(local_x) <= length / 2)
        & (np.abs(local_y) <= width / 2)
        & (np.abs(delta[:, 2]) <= height / 2)
    )


def pinhole_project(intrinsic: np.ndarray, points: np.ndarray) -> np.ndarray:
    camera_points = np.asarray(points)
    projected = camera_points @ np.asarray(intrinsic).T
    depth = projected[:, 2]
    uv = np.full((len(projected), 2), np.nan, dtype=np.float64)
    valid = np.abs(depth) > 1e-9
    uv[valid] = projected[valid, :2] / depth[valid, None]
    return uv


def project_box(
    box: list[float] | np.ndarray,
    lidar_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_width: int,
    image_height: int,
    near: float = 0.3,
) -> tuple[list[np.ndarray], list[float]] | None:
    corners = transform_points(lidar_to_camera, box_corners(box))
    edges = [
        (start, end)
        for start in range(8)
        for end in range(start + 1, 8)
        if (start ^ end).bit_count() == 1
    ]
    projected_edges: list[np.ndarray] = []
    all_points: list[np.ndarray] = []
    for start, end in edges:
        original_first, original_second = corners[start], corners[end]
        first, second = original_first.copy(), original_second.copy()
        if first[2] < near and second[2] < near:
            continue
        if first[2] < near:
            fraction = (near - original_first[2]) / (original_second[2] - original_first[2])
            first = original_first + fraction * (original_second - original_first)
        if second[2] < near:
            fraction = (near - original_second[2]) / (original_first[2] - original_second[2])
            second = original_second + fraction * (original_first - original_second)
        pixels = pinhole_project(intrinsic, np.stack([first, second]))
        projected_edges.append(pixels)
        all_points.extend(pixels)
    if not all_points:
        return None
    pixels = np.asarray(all_points)
    lower = np.clip(pixels.min(axis=0), [0, 0], [image_width - 1, image_height - 1])
    upper = np.clip(pixels.max(axis=0), [0, 0], [image_width - 1, image_height - 1])
    if upper[0] - lower[0] < 4 or upper[1] - lower[1] < 4:
        return None
    return projected_edges, [*lower.tolist(), *upper.tolist()]


def project_points(
    points: np.ndarray,
    lidar_to_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_width: int,
    image_height: int,
    min_depth: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    camera_points = transform_points(lidar_to_camera, points)
    front_indices = np.flatnonzero(camera_points[:, 2] > min_depth)
    if not len(front_indices):
        return front_indices, np.empty((0, 2), dtype=np.int32), np.empty(0)
    pixels = pinhole_project(intrinsic, camera_points[front_indices])
    inside = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] <= image_width - 1)
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] <= image_height - 1)
    )
    indices = front_indices[inside]
    return (
        indices,
        pixels[inside].astype(np.int32),
        camera_points[indices, 2],
    )
