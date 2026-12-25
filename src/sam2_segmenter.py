from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
import torch


class Sam2BoxSegmenter:
    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-small",
        device: str | torch.device = "cuda",
        chunk_size: int = 32,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        from transformers import Sam2Model, Sam2Processor

        self.device = torch.device(device)
        self.chunk_size = chunk_size
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device).eval()

    @torch.inference_mode()
    def segment(
        self,
        image_rgb: np.ndarray,
        boxes_xyxy: list[list[float]],
    ) -> list[tuple[np.ndarray, float]]:
        if not boxes_xyxy:
            return []
        results = []
        embeddings = None
        precision = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else nullcontext()
        )
        with precision:
            for start in range(0, len(boxes_xyxy), self.chunk_size):
                chunk = [
                    [float(coordinate) for coordinate in box]
                    for box in boxes_xyxy[start : start + self.chunk_size]
                ]
                inputs = self.processor(
                    images=image_rgb,
                    input_boxes=[chunk],
                    return_tensors="pt",
                ).to(self.device)
                if embeddings is None:
                    embeddings = self.model.get_image_embeddings(inputs["pixel_values"])
                output = self.model(
                    input_boxes=inputs["input_boxes"],
                    image_embeddings=embeddings,
                    multimask_output=False,
                )
                masks = self.processor.post_process_masks(
                    output.pred_masks.float().cpu(),
                    inputs["original_sizes"].cpu(),
                    binarize=False,
                )[0]
                scores = output.iou_scores.float().cpu().reshape(-1)
                results.extend(
                    (masks[index, 0].numpy() > 0, float(scores[index]))
                    for index in range(len(chunk))
                )
        return results
