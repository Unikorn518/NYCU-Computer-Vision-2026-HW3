"""Mask R-CNN model factory for HW3.

Supports multiple ResNet / ResNeXt backbones (all initialized with ImageNet
pretrained weights) plus a custom :class:`AnchorGenerator` tuned for the small
cell instances in this dataset.

References
----------
- He, K., Gkioxari, G., Dollar, P., & Girshick, R. *Mask R-CNN*. ICCV 2017.
- Lin, T.-Y. et al. *Feature Pyramid Networks for Object Detection*. CVPR 2017.
- Xie, S. et al. *Aggregated Residual Transformations for Deep Neural Networks
  (ResNeXt)*. CVPR 2017.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torchvision.models as tv_models
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.rpn import AnchorGenerator


# Map CLI backbone name to the matching torchvision weights-enum class. We
# resolve to ``.DEFAULT`` at runtime to follow upstream's recommended weights.
_BACKBONE_WEIGHTS_CLS = {
    "resnet50": "ResNet50_Weights",
    "resnet101": "ResNet101_Weights",
    "resnet152": "ResNet152_Weights",
    "resnext50_32x4d": "ResNeXt50_32X4D_Weights",
    "resnext101_32x8d": "ResNeXt101_32X8D_Weights",
}


def _resolve_backbone_weights(name: str, pretrained: bool):
    if not pretrained:
        return None
    cls_name = _BACKBONE_WEIGHTS_CLS.get(name)
    if cls_name is None:
        raise ValueError(
            f"Unsupported backbone '{name}'. Choices: "
            f"{list(_BACKBONE_WEIGHTS_CLS)}"
        )
    weights_cls = getattr(tv_models, cls_name)
    return weights_cls.DEFAULT


def build_maskrcnn(
    num_classes: int = 5,
    backbone_name: str = "resnet50",
    pretrained_backbone: bool = True,
    anchor_sizes: Sequence[int] = (16, 32, 64, 128, 256),
    aspect_ratios: Sequence[float] = (0.5, 1.0, 2.0),
    min_size: Union[int, Sequence[int]] = 800,
    max_size: int = 1333,
    box_detections_per_img: int = 500,
    rpn_post_nms_top_n_train: int = 2000,
    rpn_post_nms_top_n_test: int = 1000,
    trainable_backbone_layers: int = 3,
    # Kept for backwards compatibility with the previous API; ignored.
    use_v2: bool = True,
) -> MaskRCNN:
    """Construct a Mask R-CNN with FPN.

    Args:
        num_classes: Number of classes including background (=5 for this task).
        backbone_name: Any key in ``_BACKBONE_WEIGHTS_CLS``. ``resnet50`` is
            the standard baseline; ``resnext101_32x8d`` gives stronger features
            and stays well under the 200 M trainable-parameter budget.
        pretrained_backbone: Use ImageNet-pretrained backbone weights.
        anchor_sizes: One scale per FPN level (5 levels). Default values are
            half of torchvision's COCO defaults because cells are typically
            10-80 px (vs. 32-512 px for general COCO objects).
        aspect_ratios: Aspect ratios applied at every FPN level. Cells are
            roughly round so ``(0.5, 1.0, 2.0)`` covers the variation.
        min_size: ``int`` (single scale) or sequence of ``int`` (multi-scale
            training — torchvision's :class:`GeneralizedRCNNTransform` will
            randomly pick one each forward pass).
        max_size: Long-edge cap.
        box_detections_per_img: Cell scenes are dense; 500 is sufficient for
            the test set.
        trainable_backbone_layers: Last-K ResNet stages to fine-tune. ``3``
            keeps the early stem frozen and trains stage2..stage4.
    """
    weights = _resolve_backbone_weights(backbone_name, pretrained_backbone)
    backbone = resnet_fpn_backbone(
        backbone_name=backbone_name,
        weights=weights,
        trainable_layers=trainable_backbone_layers,
    )

    # FPN with the default LastLevelMaxPool extra block produces 5 levels
    # (P2..P6); we therefore need 5 anchor scales.
    anchor_sizes_per_level: Tuple[Tuple[int, ...], ...] = tuple(
        (int(s),) for s in anchor_sizes
    )
    aspect_ratios_per_level = (tuple(float(a) for a in aspect_ratios),) * len(
        anchor_sizes_per_level
    )
    rpn_anchor_generator = AnchorGenerator(
        anchor_sizes_per_level, aspect_ratios_per_level
    )

    # ``min_size`` may be int or sequence — both supported by torchvision's
    # GeneralizedRCNNTransform (sequence triggers per-step random scale).
    if isinstance(min_size, (list, tuple)):
        min_size_arg: Union[int, Tuple[int, ...]] = tuple(int(s) for s in min_size)
    else:
        min_size_arg = int(min_size)

    model = MaskRCNN(
        backbone,
        num_classes=num_classes,
        rpn_anchor_generator=rpn_anchor_generator,
        min_size=min_size_arg,
        max_size=int(max_size),
        box_detections_per_img=box_detections_per_img,
        rpn_post_nms_top_n_train=rpn_post_nms_top_n_train,
        rpn_post_nms_top_n_test=rpn_post_nms_top_n_test,
    )
    return model


def load_checkpoint(
    model: torch.nn.Module,
    ckpt_path: str,
    map_location: Optional[str] = None,
) -> dict:
    """Load weights from ``ckpt_path`` into ``model`` (strict)."""
    ckpt = torch.load(ckpt_path, map_location=map_location or "cpu")
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    return ckpt if isinstance(ckpt, dict) else {"model": ckpt}
