from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


POINT_CLOUD_MIN = np.array([-51.2, -51.2, -5.0], dtype=np.float32)
POINT_CLOUD_MAX = np.array([51.2, 51.2, 3.0], dtype=np.float32)
VOXEL_SIZE = 0.2
GRID_SIZE = 512
MAX_POINTS_PER_VOXEL = 20
MAX_VOXELS = 40_000
TASKS = (
    ("car",),
    ("truck", "construction_vehicle"),
    ("bus", "trailer"),
    ("barrier",),
    ("motorcycle", "bicycle"),
    ("pedestrian", "traffic_cone"),
)
NMS_RADII = (4, 12, 10, 1, 0.85, 0.175)


def voxelize(points: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 5:
        raise ValueError("points must have shape (N, 5): x, y, z, intensity, time")
    points = points[
        ((points[:, :3] >= POINT_CLOUD_MIN) & (points[:, :3] < POINT_CLOUD_MAX)).all(1)
    ]
    if not len(points):
        raise ValueError("No LiDAR points fall inside the configured point-cloud range")
    grid = np.floor((points[:, :2] - POINT_CLOUD_MIN[:2]) / VOXEL_SIZE).astype(
        np.int64
    )
    grid = np.clip(grid, 0, GRID_SIZE - 1)
    keys = grid[:, 1] * GRID_SIZE + grid[:, 0]
    _, first_indices, inverse = np.unique(
        keys, return_index=True, return_inverse=True
    )
    voxel_order = np.empty(len(first_indices), dtype=np.int64)
    voxel_order[np.argsort(first_indices)] = np.arange(len(first_indices))
    voxel_ids = voxel_order[inverse]
    point_order = np.argsort(voxel_ids, kind="stable")
    counts = np.bincount(voxel_ids)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    ranks = np.arange(len(point_order)) - starts
    sorted_voxel_ids = voxel_ids[point_order]
    keep = (ranks < MAX_POINTS_PER_VOXEL) & (sorted_voxel_ids < MAX_VOXELS)
    voxel_count = min(len(first_indices), MAX_VOXELS)

    voxels = np.zeros(
        (voxel_count, MAX_POINTS_PER_VOXEL, 5), dtype=np.float32
    )
    voxels[sorted_voxel_ids[keep], ranks[keep]] = points[point_order[keep]]
    coordinates = np.zeros((voxel_count, 2), dtype=np.int64)
    coordinates[voxel_ids] = grid
    point_counts = np.minimum(counts[:voxel_count], MAX_POINTS_PER_VOXEL)
    return (
        torch.from_numpy(voxels),
        torch.from_numpy(point_counts.astype(np.int64)),
        torch.from_numpy(coordinates),
    )


def _conv_bn_relu(
    input_channels: int,
    output_channels: int,
    kernel_size: int = 3,
    stride: int = 1,
    padding: int = 1,
    epsilon: float = 1e-3,
) -> list[nn.Module]:
    return [
        nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size,
            stride,
            padding,
            bias=False,
        ),
        nn.BatchNorm2d(output_channels, eps=epsilon),
        nn.ReLU(),
    ]


class PFNLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(11, 64, bias=False)
        self.norm = nn.BatchNorm1d(64, eps=1e-3)


class PillarFeatureNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pfn_layers = nn.ModuleList([PFNLayer()])

    def forward(
        self, voxels: torch.Tensor, point_counts: torch.Tensor, coordinates: torch.Tensor
    ) -> torch.Tensor:
        xyz = voxels[..., :3]
        cluster = xyz - xyz.sum(1, keepdim=True) / point_counts.view(-1, 1, 1)
        center = xyz.clone()
        center[..., 0] -= coordinates[:, 0:1] * VOXEL_SIZE + VOXEL_SIZE / 2 - 51.2
        center[..., 1] -= coordinates[:, 1:2] * VOXEL_SIZE + VOXEL_SIZE / 2 - 51.2
        center[..., 2] += 1.0
        features = torch.cat([voxels, cluster, center], dim=-1)
        valid_points = (
            torch.arange(MAX_POINTS_PER_VOXEL, device=voxels.device)[None]
            < point_counts[:, None]
        )
        features = features * valid_points[..., None]
        layer = self.pfn_layers[0]
        features = F.relu(layer.norm(layer.linear(features).transpose(1, 2)))
        return features.max(2).values


class SECONDBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        input_channels = 64
        for output_channels, repeats in zip((64, 128, 256), (3, 5, 5)):
            layers = _conv_bn_relu(input_channels, output_channels, stride=2)
            for _ in range(repeats):
                layers += _conv_bn_relu(output_channels, output_channels)
            self.blocks.append(nn.Sequential(*layers))
            input_channels = output_channels

    def forward(self, features: torch.Tensor) -> list[torch.Tensor]:
        outputs = []
        for block in self.blocks:
            features = block(features)
            outputs.append(features)
        return outputs


class SECONDFeaturePyramid(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        upsampling = (
            nn.Conv2d(64, 128, 2, 2, bias=False),
            nn.Conv2d(128, 128, 1, 1, bias=False),
            nn.ConvTranspose2d(256, 128, 2, 2, bias=False),
        )
        self.deblocks = nn.ModuleList(
            [
                nn.Sequential(
                    layer,
                    nn.BatchNorm2d(128, eps=1e-3),
                    nn.ReLU(),
                )
                for layer in upsampling
            ]
        )

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(
            [deblock(feature) for deblock, feature in zip(self.deblocks, features)],
            dim=1,
        )


class ConvBN(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(output_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(features)))


class TaskHead(nn.Module):
    def __init__(self, class_count: int) -> None:
        super().__init__()
        channels = {
            "reg": 2,
            "height": 1,
            "dim": 3,
            "rot": 2,
            "vel": 2,
            "heatmap": class_count,
        }
        for name, output_channels in channels.items():
            setattr(
                self,
                name,
                nn.Sequential(
                    ConvBN(64, 64),
                    nn.Conv2d(64, output_channels, 3, 1, 1),
                ),
            )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            name: getattr(self, name)(features)
            for name in ("reg", "height", "dim", "rot", "vel", "heatmap")
        }


class DetectionHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared_conv = ConvBN(384, 64)
        self.task_heads = nn.ModuleList([TaskHead(len(task)) for task in TASKS])

    def forward(self, features: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        features = self.shared_conv(features)
        return [head(features) for head in self.task_heads]


class CenterPointPillar(nn.Module):
    """PyTorch port of the nuScenes CenterPoint pillar02 inference architecture."""

    def __init__(self) -> None:
        super().__init__()
        self.pts_voxel_encoder = PillarFeatureNet()
        self.pts_backbone = SECONDBackbone()
        self.pts_neck = SECONDFeaturePyramid()
        self.pts_bbox_head = DetectionHead()

    def forward(
        self, voxels: torch.Tensor, point_counts: torch.Tensor, coordinates: torch.Tensor
    ) -> list[dict[str, torch.Tensor]]:
        pillar_features = self.pts_voxel_encoder(voxels, point_counts, coordinates)
        canvas = pillar_features.new_zeros(64, GRID_SIZE * GRID_SIZE)
        canvas[:, coordinates[:, 1] * GRID_SIZE + coordinates[:, 0]] = pillar_features.T
        features = canvas.view(1, 64, GRID_SIZE, GRID_SIZE)
        return self.pts_bbox_head(
            self.pts_neck(self.pts_backbone(features))
        )


def load_centerpoint(
    checkpoint_path: str | Path, device: str | torch.device
) -> CenterPointPillar:
    path = Path(checkpoint_path)
    if not path.is_file() or path.stat().st_size < 10 * 1024**2:
        raise FileNotFoundError(f"CenterPoint checkpoint is missing or too small: {path}")
    model = CenterPointPillar()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _circle_nms(
    centers: np.ndarray,
    scores: np.ndarray,
    radius_squared: float,
    max_keep: int = 83,
) -> list[int]:
    order = scores.argsort()[::-1]
    suppressed = np.zeros(len(centers), dtype=bool)
    keep = []
    for index in order:
        if not suppressed[index]:
            keep.append(int(index))
            suppressed |= ((centers - centers[index]) ** 2).sum(axis=1) <= radius_squared
    return keep[:max_keep]


def decode(
    outputs: list[dict[str, torch.Tensor]], score_threshold: float = 0.1
) -> list[dict[str, Any]]:
    detections = []
    for task_names, radius, output in zip(TASKS, NMS_RADII, outputs):
        heatmap = output["heatmap"][0].sigmoid()
        _, height, width = heatmap.shape
        scores, indices = heatmap.flatten().topk(500)
        classes = indices // (height * width)
        positions = indices % (height * width)

        def gather(name: str) -> torch.Tensor:
            return output[name][0].flatten(1)[:, positions].T

        offsets = gather("reg")
        z = gather("height")
        dimensions = gather("dim").exp()
        rotation = gather("rot")
        velocity = gather("vel")
        x = ((positions % width).float() + offsets[:, 0]) * 4 * VOXEL_SIZE - 51.2
        y = ((positions // width).float() + offsets[:, 1]) * 4 * VOXEL_SIZE - 51.2
        yaw = torch.atan2(rotation[:, 0], rotation[:, 1])
        boxes = torch.cat(
            [
                x[:, None],
                y[:, None],
                z,
                dimensions,
                yaw[:, None],
                velocity,
            ],
            dim=1,
        )
        valid = (
            (scores > score_threshold)
            & (boxes[:, :2].abs() <= 61.2).all(1)
            & (boxes[:, 2].abs() <= 10)
        )
        boxes = boxes[valid].cpu().numpy()
        task_scores = scores[valid].cpu().numpy()
        task_classes = classes[valid].cpu().numpy()
        for index in _circle_nms(boxes[:, :2], task_scores, radius):
            detections.append(
                {
                    "box": boxes[index].astype(float),
                    "score": float(task_scores[index]),
                    "label": task_names[int(task_classes[index])],
                }
            )
    return detections


@torch.inference_mode()
def detect(
    model: CenterPointPillar,
    points: np.ndarray,
    device: str | torch.device,
    score_threshold: float = 0.1,
) -> list[dict[str, Any]]:
    voxels, counts, coordinates = voxelize(points)
    tensors = (voxels.to(device), counts.to(device), coordinates.to(device))
    return decode(model(*tensors), score_threshold=score_threshold)
