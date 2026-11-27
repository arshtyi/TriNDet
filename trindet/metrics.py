"""COCO box AP on the official training holdout; no test labels are consumed."""

from contextlib import redirect_stdout
from io import StringIO
from typing import cast

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import Tensor


class BoxAP:
    def __init__(self) -> None:
        self.images: list[dict[str, int]] = []
        self.truth: list[dict] = []
        self.found: list[dict] = []

    def add(self, target: dict[str, Tensor], prediction: dict[str, Tensor]) -> None:
        image_id = len(self.images) + 1
        self.images.append({"id": image_id})
        for rows, values in ((self.truth, target), (self.found, prediction)):
            boxes = values["boxes"].detach().cpu().tolist()
            labels = values["labels"].detach().cpu().tolist()
            scores = values["scores"].detach().cpu().tolist() if "scores" in values else None
            for i, ((x1, y1, x2, y2), label) in enumerate(zip(boxes, labels, strict=True)):
                w, h = x2 - x1, y2 - y1
                row = {
                    "id": len(rows) + 1,
                    "image_id": image_id,
                    "category_id": label,
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
                if scores is not None:
                    row["score"] = scores[i]
                rows.append(row)

    def compute(self, *, breakdown: bool = False) -> tuple[float, float]:
        if not self.truth:
            raise ValueError("Cannot measure AP: validation split has no valid ground truth")
        with redirect_stdout(StringIO()):
            datasets = []
            for rows in (self.truth, self.found):
                coco = COCO()
                coco.dataset = {
                    "images": self.images,
                    "categories": [{"id": i} for i in range(12)],
                    "annotations": rows,
                }
                coco.createIndex()
                datasets.append(coco)
            evaluation = COCOeval(*datasets, iouType="bbox")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        if breakdown:
            print(f"AP75={evaluation.stats[2]:.4f} small={evaluation.stats[3]:.4f} "
                  f"medium={evaluation.stats[4]:.4f} large={evaluation.stats[5]:.4f}")
            per_class = []
            precisions = cast(np.ndarray, evaluation.eval["precision"])
            for i, c in enumerate(evaluation.params.catIds):
                precision = precisions[:, :, i, 0, -1]
                valid = precision[precision >= 0]
                per_class.append(f"{c}:{valid.mean():.3f}" if valid.size else f"{c}:n/a")
            print("AP by class ID:", " ".join(per_class))
        return float(evaluation.stats[0]), float(evaluation.stats[1])
