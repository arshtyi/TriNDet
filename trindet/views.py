"""Fuse detections from an original image and its horizontal reflection."""

import torch
from torch import Tensor
from torchvision.ops import batched_nms, box_iou, clip_boxes_to_image


def _prepare(
    prediction: dict[str, Tensor], size: tuple[int, int], reflect: bool
) -> tuple[Tensor, Tensor, Tensor]:
    boxes = prediction["boxes"].float()
    scores = prediction["scores"].float()
    valid = torch.isfinite(boxes).all(dim=1) & (scores > 0) & (scores <= 1)
    if reflect:
        width = size[1]
        x1, y1, x2, y2 = boxes.unbind(dim=1)
        boxes = torch.stack((width - x2, y1, width - x1, y2), dim=1)
    boxes = clip_boxes_to_image(boxes, size)
    valid &= (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    keep = valid.nonzero(as_tuple=True)[0]
    return boxes[keep], scores[keep], prediction["labels"][keep]


@torch.no_grad()
def fuse_views(
    images: list[Tensor], originals: list[dict[str, Tensor]], others: list[dict[str, Tensor]],
    *, reflected: bool,
) -> list[dict[str, Tensor]]:
    """Pair mutual best same-class IoUs >= 0.55 in unpadded input XYXY pixels.

    Average paired coordinates in proportion to their scores. Their new score is
    hi + 0.15 * lo * (1 - hi), a modest agreement bonus; singletons keep their
    score. Apply same-class NMS at IoU 0.60 and keep the top 100 per image.
    """
    outputs = []
    for image, original, other in zip(images, originals, others, strict=True):
        size = (image.shape[-2], image.shape[-1])
        boxes, scores, labels = _prepare(original, size, reflect=False)
        other_boxes, other_scores, other_labels = _prepare(other, size, reflect=reflected)
        if len(boxes) and len(other_boxes):
            overlap = box_iou(boxes, other_boxes)
            overlap.masked_fill_(labels[:, None] != other_labels[None, :], -1)
            iou, best_other = overlap.max(dim=1)
            best_original = overlap.argmax(dim=0)
            # A reciprocal match gives each box at most one vote, even in a crowd.
            indices = torch.arange(len(boxes), device=boxes.device)
            paired = ((iou >= 0.55) & (best_original[best_other] == indices)).nonzero(as_tuple=True)[0]
            partners = best_other[paired]
            a, b = scores[paired], other_scores[partners]
            boxes[paired] = torch.lerp(boxes[paired], other_boxes[partners], (b / (a + b))[:, None])
            hi, lo = torch.maximum(a, b), torch.minimum(a, b)
            scores[paired] = hi + 0.15 * lo * (1 - hi)

            unused = torch.ones_like(other_scores, dtype=torch.bool)
            unused[partners] = False
            remaining = unused.nonzero(as_tuple=True)[0]
            boxes = torch.cat((boxes, other_boxes[remaining]))
            scores = torch.cat((scores, other_scores[remaining]))
            labels = torch.cat((labels, other_labels[remaining]))
        elif not len(boxes):
            boxes, scores, labels = other_boxes, other_scores, other_labels

        keep = batched_nms(boxes, scores, labels, 0.60)[:100]
        outputs.append({"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]})
    return outputs
