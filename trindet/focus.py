"""Train-only scale and translation augmentation for aligned RGB, IR and depth."""

import math
import random
from collections import Counter
from pathlib import Path

from torch import Tensor
from torch.nn import functional as F

from .data import Frames


class FocusFrames(Frames):
    """Apply the Frames train augmentations once, then choose one shared geometry.

    Keep 35% of views at their original scale and location. On annotated frames,
    35% get an object-centered crop with zoom uniform in [1.2, 1.75]. Sample an
    object with weight 1 / sqrt(class_count * max(relative_box_area, 0.0001)).
    The remaining views use zoom uniform in [0.75, 1.3] with random placement.
    Unannotated frames use that random placement for all 65% of warped views.
    """

    def __init__(self, root: Path) -> None:
        super().__init__(root, "train", augment=True)
        self._class_counts = Counter(row[0] for rows in self.annotations.values() for row in rows)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor], str]:
        image, target, stem = super().__getitem__(index)
        draw = random.random()
        if draw < 0.35:
            return image, target, stem

        h, w = image.shape[-2:]
        boxes = target["boxes"]
        rows = self.annotations[stem]
        if draw < 0.70 and rows:
            weights = [
                1 / math.sqrt(self._class_counts[label] * max((x2 - x1) * (y2 - y1), 0.0001))
                for label, x1, y1, x2, y2 in rows
            ]
            chosen = random.choices(range(len(rows)), weights=weights, k=1)[0]
            # Use the post-flip coordinates. Jitter the object's position within the crop.
            x1, y1, x2, y2 = boxes[chosen].tolist()
            zoom = random.uniform(1.2, 1.75)
            crop_w, crop_h = max(1, round(w / zoom)), max(1, round(h / zoom))
            left = round((x1 + x2) / 2 - random.uniform(0.35, 0.65) * crop_w)
            top = round((y1 + y2) / 2 - random.uniform(0.35, 0.65) * crop_h)
            left, top = min(max(0, left), w - crop_w), min(max(0, top), h - crop_h)
        else:
            zoom = random.uniform(0.75, 1.3)
            crop_w, crop_h = min(w, max(1, round(w / zoom))), min(h, max(1, round(h / zoom)))
            left, top = random.randint(0, w - crop_w), random.randint(0, h - crop_h)

        # Crop before upsampling, so even the largest zoom needs only the original canvas size.
        out_w, out_h = min(w, max(1, round(w * zoom))), min(h, max(1, round(h * zoom)))
        crop = image[None, :, top : top + crop_h, left : left + crop_w]
        pad_x, pad_y = random.randint(0, w - out_w), random.randint(0, h - out_h)
        # Zero padding matches Frames' missing-modality sentinel and invalid depth.
        canvas = image.new_zeros(image.shape) if (out_h, out_w) != (h, w) else image.new_empty(image.shape)
        patch = canvas[:, pad_y : pad_y + out_h, pad_x : pad_x + out_w]
        size = (out_h, out_w)
        patch[:4] = F.interpolate(crop[:, :4], size=size, mode="bilinear", align_corners=False)[0]
        patch[4:] = F.interpolate(crop[:, 4:], size=size, mode="nearest-exact")[0]

        # Pixel edges follow x' = (x - left) * out_w / crop_w + pad_x, likewise for y.
        boxes -= boxes.new_tensor([left, top, left, top])
        boxes *= boxes.new_tensor([out_w / crop_w, out_h / crop_h] * 2)
        boxes += boxes.new_tensor([pad_x, pad_y, pad_x, pad_y])
        full_area = (boxes[:, 2:] - boxes[:, :2]).prod(dim=1)
        boxes[:, 0::2].clamp_(pad_x, pad_x + out_w)
        boxes[:, 1::2].clamp_(pad_y, pad_y + out_h)
        sides = boxes[:, 2:] - boxes[:, :2]
        keep = (sides >= 1).all(dim=1) & (sides.prod(dim=1) >= 0.35 * full_area)
        return canvas, {"boxes": boxes[keep], "labels": target["labels"][keep]}, stem
