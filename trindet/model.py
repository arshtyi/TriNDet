"""Anchor-free early fusion of co-registered RGB, infrared and depth images."""

from functools import partial

from torch import Tensor, nn
from torchvision.models import resnet18
from torchvision.models.detection import FCOS
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelP6P7


class _Backbone(nn.Module):
    out_channels = 128

    def __init__(self) -> None:
        super().__init__()
        group_norm = partial(nn.GroupNorm, 32)
        resnet = resnet18(weights=None, norm_layer=group_norm)
        fusion = nn.Conv2d(5, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(fusion.weight, mode="fan_out", nonlinearity="relu")
        self.to_c3 = nn.Sequential(
            fusion, resnet.bn1, resnet.relu, resnet.maxpool, resnet.layer1, resnet.layer2
        )
        self.to_c4 = resnet.layer3
        self.to_c5 = resnet.layer4
        self.fpn = FeaturePyramidNetwork(
            [128, 256, 512],
            self.out_channels,
            extra_blocks=LastLevelP6P7(self.out_channels, self.out_channels),
            norm_layer=group_norm,
        )

    def _pyramid(self, c3: Tensor) -> dict[str, Tensor]:
        c4 = self.to_c4(c3)
        c5 = self.to_c5(c4)
        return self.fpn({"p3": c3, "p4": c4, "p5": c5})

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        return self._pyramid(self.to_c3(x))

    def forward_with_c2(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # Expose stride-4 detail without registering a second stem or changing FCOS keys.
        conv, norm, relu, pool, layer1, layer2 = self.to_c3
        c2 = layer1(pool(relu(norm(conv(x)))))
        return c2, self._pyramid(layer2(c2))


class _LongEdgeTransform(GeneralizedRCNNTransform):
    def resize(
        self, image: Tensor, target: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, dict[str, Tensor] | None]:
        # Cached images already fit. Do not resample them or adjust their target boxes.
        if max(image.shape[-2:]) <= self.max_size:
            return image, target
        return super().resize(image, target)


def build_model(long_edge: int, score_thresh: float = 0.01) -> FCOS:
    """Build a randomly initialized detector; training and inference need no downloads.

    Inputs are float [R,G,B,IR,D] tensors in [0,1]. Boxes are XYXY in unpadded
    input pixels. FCOS uses sigmoid logits: a matched class 0 is foreground, and
    an unmatched point has an all-zero class target, not a background logit.
    """
    if long_edge < 1:
        raise ValueError("long_edge must be positive")
    backbone = _Backbone()
    model = FCOS(
        backbone,
        num_classes=12,
        head=FCOSHead(backbone.out_channels, num_anchors=1, num_classes=12, num_convs=2),
        score_thresh=score_thresh,
        nms_thresh=0.6,
        detections_per_img=100,
    )
    # Equal min/max makes the long-edge cap binding for oversized inputs, regardless of aspect.
    model.transform = _LongEdgeTransform(
        min_size=long_edge, max_size=long_edge, image_mean=[0.5] * 5, image_std=[0.25] * 5
    )
    return model
