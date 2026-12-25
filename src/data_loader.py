
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import pose_matrix, quat_to_rotation, sensor_to_global, transform_points


CAMERAS = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
)

CLASS_RANGES = {
    "car": 50,
    "truck": 50,
    "construction_vehicle": 50,
    "bus": 50,
    "trailer": 50,
    "barrier": 30,
    "motorcycle": 40,
    "bicycle": 40,
    "pedestrian": 40,
    "traffic_cone": 30,
}


def detection_class(category_name: str) -> str | None:
    if category_name.startswith("human.pedestrian."):
        pedestrian_type = category_name.rsplit(".", 1)[-1]
        return (
            "pedestrian"
            if pedestrian_type
            in {"adult", "child", "construction_worker", "police_officer"}
            else None
        )
    return {
        "vehicle.car": "car",
        "vehicle.truck": "truck",
        "vehicle.construction": "construction_vehicle",
        "vehicle.bus.bendy": "bus",
        "vehicle.bus.rigid": "bus",
        "vehicle.trailer": "trailer",
        "vehicle.motorcycle": "motorcycle",
        "vehicle.bicycle": "bicycle",
        "movable_object.barrier": "barrier",
        "movable_object.trafficcone": "traffic_cone",
    }.get(category_name)


class NuScenesMini:
    """Read nuScenes tables and sensor files without the nuScenes devkit."""

    def __init__(self, data_path: str | Path):
        self.data_path = Path(data_path).expanduser()
        if not self.data_path.exists():
            raise FileNotFoundError(f"nuScenes data path does not exist: {self.data_path}")
        self.table_dir, self.root = self._locate_dataset(self.data_path)
        self.scenes = self._read_table("scene")
        self.samples = self._read_table("sample")
        self.sample_data = self._read_table("sample_data")
        self.ego_poses = self._read_table("ego_pose")
        self.calibrated_sensors = self._read_table("calibrated_sensor")
        self.sensors = self._read_table("sensor")
        self.annotations = self._read_table("sample_annotation")
        self.instances = self._read_table("instance")
        self.categories = self._read_table("category")
        self.keyframes: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        self.annotations_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in self.sample_data.values():
            if record["is_key_frame"]:
                self.keyframes[record["sample_token"]][self.channel(record)] = record
        for annotation in self.annotations.values():
            self.annotations_by_sample[annotation["sample_token"]].append(annotation)

    @staticmethod
    def _locate_dataset(data_path: Path) -> tuple[Path, Path]:
        candidates = list(data_path.rglob("v1.0-mini/sample_data.json"))
        if not candidates and (data_path / "sample_data.json").is_file():
            candidates = [data_path / "sample_data.json"]
        if not candidates:
            raise FileNotFoundError(
                f"Could not find v1.0-mini/sample_data.json under {data_path}"
            )
        table_dir = candidates[0].parent
        root = table_dir.parent
        if not (root / "samples" / "LIDAR_TOP").is_dir():
            sample_dirs = list(data_path.rglob("samples/LIDAR_TOP"))
            if not sample_dirs:
                raise FileNotFoundError(f"Could not find samples/LIDAR_TOP under {data_path}")
            root = sample_dirs[0].parents[1]
        return table_dir, root

    def _read_table(self, name: str) -> dict[str, dict[str, Any]]:
        path = self.table_dir / f"{name}.json"
        with path.open(encoding="utf-8") as stream:
            records = json.load(stream)
        return {record["token"]: record for record in records}

    def channel(self, sample_data: dict[str, Any]) -> str:
        calibration = self.calibrated_sensors[sample_data["calibrated_sensor_token"]]
        return self.sensors[calibration["sensor_token"]]["channel"]

    def scene_frames(
        self, scene_name: str, start: int = 0, count: int | None = None
    ) -> list[str]:
        matches = [scene for scene in self.scenes.values() if scene["name"] == scene_name]
        if not matches:
            raise KeyError(f"Scene not found: {scene_name}")
        token = matches[0]["first_sample_token"]
        scene_tokens: list[str] = []
        while token:
            scene_tokens.append(token)
            token = self.samples[token]["next"]
        selected = scene_tokens[start:] if count is None else scene_tokens[start : start + count]
        if count is not None and len(selected) != count:
            raise ValueError(
                f"Requested {count} frames at offset {start}, but scene has "
                f"{len(scene_tokens)} frames"
            )
        return selected

    def camera_record(self, sample_token: str, camera: str) -> dict[str, Any]:
        try:
            return self.keyframes[sample_token][camera]
        except KeyError as error:
            raise KeyError(f"Missing keyframe {camera} for sample {sample_token}") from error

    def sensor_transform(self, sample_data: dict[str, Any]) -> np.ndarray:
        return sensor_to_global(sample_data, self.ego_poses, self.calibrated_sensors)

    def file_path(self, sample_data: dict[str, Any]) -> Path:
        path = self.root / sample_data["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Sensor file not found: {path}")
        return path

    def load_lidar(self, sample_data: dict[str, Any]) -> np.ndarray:
        points = np.fromfile(self.file_path(sample_data), dtype=np.float32)
        if points.size % 5:
            raise ValueError(f"Unexpected LiDAR point count in {sample_data['filename']}")
        return points.reshape(-1, 5).copy()

    def load_sweeps(
        self, sample_token: str, previous_sweeps: int = 9
    ) -> tuple[np.ndarray, int]:
        if previous_sweeps < 0:
            raise ValueError("previous_sweeps must be >= 0")
        reference = self.keyframes[sample_token]["LIDAR_TOP"]
        current = self.load_lidar(reference)
        current[:, 4] = 0
        keyframe_count = len(current)
        reference_inverse = np.linalg.inv(self.sensor_transform(reference))
        clouds = [current]
        record = reference
        for _ in range(previous_sweeps):
            previous_token = record["prev"]
            if not previous_token:
                break
            record = self.sample_data[previous_token]
            points = self.load_lidar(record)
            points = points[~((np.abs(points[:, 0]) < 1) & (np.abs(points[:, 1]) < 1))]
            points[:, :3] = transform_points(
                reference_inverse @ self.sensor_transform(record), points[:, :3]
            )
            points[:, 4] = (reference["timestamp"] - record["timestamp"]) * 1e-6
            clouds.append(points)
        while len(clouds) <= previous_sweeps:
            clouds.append(current.copy())
        return np.concatenate(clouds).astype(np.float32, copy=False), keyframe_count

    def load_ground_truth(self, sample_token: str) -> list[dict[str, Any]]:
        lidar_record = self.keyframes[sample_token]["LIDAR_TOP"]
        global_to_lidar = np.linalg.inv(self.sensor_transform(lidar_record))
        lidar_to_ego = pose_matrix(
            self.calibrated_sensors[lidar_record["calibrated_sensor_token"]]
        )
        result = []
        for annotation in self.annotations_by_sample[sample_token]:
            category_token = self.instances[annotation["instance_token"]]["category_token"]
            category_name = self.categories[category_token]["name"]
            label = detection_class(category_name)
            if (
                label is None
                or annotation["num_lidar_pts"] + annotation["num_radar_pts"] == 0
            ):
                continue
            center = transform_points(
                global_to_lidar,
                np.asarray(annotation["translation"], dtype=np.float64)[None, :],
            )[0]
            rotation = (
                global_to_lidar[:3, :3] @ quat_to_rotation(annotation["rotation"])
            )
            width, length, height = annotation["size"]
            box = np.array(
                [
                    *center,
                    length,
                    width,
                    height,
                    np.arctan2(rotation[1, 0], rotation[0, 0]),
                ],
                dtype=np.float64,
            )
            ego_center = transform_points(lidar_to_ego, box[None, :3])[0]
            if np.linalg.norm(ego_center[:2]) <= CLASS_RANGES[label]:
                result.append({"label": label, "box": box})
        return result
