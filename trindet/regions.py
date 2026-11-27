"""Two-stage detection on the five-channel FCOS feature pyramid."""

from typing import cast

from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import MultiScaleRoIAlign

from .model import _Backbone, _LongEdgeTransform


class _RegionPyramid(nn.Module):
    out_channels = _Backbone.out_channels

    def __init__(self) -> None:
        super().__init__()
        self.fcos = _Backbone()
        self.c2_lateral = nn.Sequential(
            nn.Conv2d(64, self.out_channels, 1, bias=False),
            nn.GroupNorm(32, self.out_channels),
        )

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        c2, pyramid = self.fcos.forward_with_c2(images)
        p2 = self.c2_lateral(c2) + F.interpolate(pyramid["p3"], size=c2.shape[-2:], mode="nearest")
        # Feed P7 context back to P6 so both pretrained extra blocks receive gradients.
        p6 = pyramid["p6"]
        p6 = p6 + F.interpolate(pyramid["p7"], size=p6.shape[-2:], mode="nearest")
        return {"p2": p2, "p3": pyramid["p3"], "p4": pyramid["p4"], "p5": pyramid["p5"], "p6": p6}


class RegionDetector(nn.Module):
    """End-to-end Faster R-CNN with zero-based foreground labels at the engine boundary."""

    def __init__(self, long_edge: int, score_thresh: float = 0.01) -> None:
        super().__init__()
        if long_edge < 1:
            raise ValueError("long_edge must be positive")
        backbone = _RegionPyramid()
        # At edge 960, sqrt(box area) has 10th/50th/90th percentiles of 16/41/133 px.
        sizes = ((16,), (32,), (64,), (128,), (256,))
        anchors = AnchorGenerator(sizes, ((0.5, 1.0, 2.0),) * len(sizes))
        pool_size = 5
        roi_pool = MultiScaleRoIAlign(
            ["p2", "p3", "p4", "p5", "p6"], pool_size, sampling_ratio=2, canonical_scale=128
        )
        width = 256
        box_head = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(backbone.out_channels * pool_size**2, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.ReLU(),
        )
        self.detector = FasterRCNN(
            backbone,
            rpn_anchor_generator=anchors,
            rpn_pre_nms_top_n_train=1000,
            rpn_pre_nms_top_n_test=600,
            rpn_post_nms_top_n_train=512,
            rpn_post_nms_top_n_test=300,
            box_roi_pool=roi_pool,
            box_head=box_head,
            box_predictor=FastRCNNPredictor(width, 13),
            box_batch_size_per_image=256,
            box_score_thresh=score_thresh,
            box_nms_thresh=0.6,
            box_detections_per_img=100,
        )
        self.detector.transform = _LongEdgeTransform(
            min_size=long_edge, max_size=long_edge, image_mean=[0.5] * 5, image_std=[0.25] * 5
        )

    def load_fcos(self, state: dict[str, Tensor]) -> None:
        """Initialize the complete feature extractor from an official-training FCOS state dict."""
        backbone = cast(_RegionPyramid, self.detector.backbone)
        backbone.fcos.load_state_dict(
            {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")},
            strict=True,
        )

    def forward(
        self, images: list[Tensor], targets: list[dict[str, Tensor]] | None = None
    ) -> dict[str, Tensor] | list[dict[str, Tensor]]:
        # Faster R-CNN reserves 0 for background. Leave caller-owned targets untouched.
        if targets is not None:
            targets = [{**target, "labels": target["labels"] + 1} for target in targets]
        result = self.detector(images, targets)
        if self.training:
            return result
        for detection in result:
            detection["labels"] = detection["labels"] - 1
        return result
