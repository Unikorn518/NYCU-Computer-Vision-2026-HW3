"""Inference script that produces ``test-results.json`` for CodaBench.

Usage
-----
    python -m src.inference \\
        --data_root ./hw3_data_release \\
        --checkpoint ./checkpoints/model_best.pth \\
        --output ./test-results.json \\
        --backbone resnext101_32x8d \\
        --tta flip4
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
from torchvision.ops import nms
from tqdm import tqdm

from .dataset import _read_rgb
from .model import build_maskrcnn, load_checkpoint
from .utils import encode_mask_rle


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HW3 inference")
    p.add_argument(
        "--data_root", type=str, required=True, help="Path to hw3_data_release/"
    )
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default="./test-results.json")
    p.add_argument(
        "--score_thr",
        type=float,
        default=0.05,
        help="Drop predictions with score < this value.",
    )
    p.add_argument(
        "--mask_thr",
        type=float,
        default=0.5,
        help="Threshold to binarize soft mask predictions.",
    )
    p.add_argument("--min_size", type=int, default=800)
    p.add_argument("--max_size", type=int, default=1333)
    # ---- Must match training settings ----
    p.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=[
            "resnet50",
            "resnet101",
            "resnet152",
            "resnext50_32x4d",
            "resnext101_32x8d",
        ],
    )
    p.add_argument(
        "--anchor_sizes",
        type=int,
        nargs=5,
        default=[16, 32, 64, 128, 256],
    )
    p.add_argument(
        "--aspect_ratios",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0],
    )
    # ---- TTA ----
    p.add_argument(
        "--tta",
        type=str,
        default="none",
        choices=["none", "hflip", "flip4"],
        help="Test-time augmentation. 'hflip' = original + horizontal flip; "
        "'flip4' = original + h + v + hv (4 passes, ~+1-2 AP).",
    )
    p.add_argument(
        "--tta_iou",
        type=float,
        default=0.5,
        help="IoU threshold for class-wise NMS that merges TTA predictions.",
    )
    p.add_argument(
        "--no_v2",
        action="store_true",
        help="(kept for CLI compatibility; ignored)",
    )
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="cuda / cpu (auto-detect if omitted).",
    )
    return p.parse_args()


def load_test_index(data_root: str) -> List[Dict]:
    """Read ``test_image_name_to_ids.json`` and return its parsed list."""
    path = os.path.join(data_root, "test_image_name_to_ids.json")
    with open(path, "r") as f:
        return json.load(f)


@torch.no_grad()
def _forward_one(
    model: torch.nn.Module,
    img_tensor: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Single forward pass that returns CPU tensors (saves GPU memory)."""
    out = model([img_tensor])[0]
    return {k: v.detach().cpu() for k, v in out.items()}


def _flip_pred_h(pred: Dict[str, torch.Tensor], W: int) -> Dict[str, torch.Tensor]:
    """Un-flip predictions made on a horizontally flipped image."""
    out = dict(pred)
    out["masks"] = pred["masks"].flip(-1)
    boxes = pred["boxes"].clone()
    new_boxes = boxes.clone()
    new_boxes[:, 0] = W - boxes[:, 2]
    new_boxes[:, 2] = W - boxes[:, 0]
    out["boxes"] = new_boxes
    return out


def _flip_pred_v(pred: Dict[str, torch.Tensor], H: int) -> Dict[str, torch.Tensor]:
    """Un-flip predictions made on a vertically flipped image."""
    out = dict(pred)
    out["masks"] = pred["masks"].flip(-2)
    boxes = pred["boxes"].clone()
    new_boxes = boxes.clone()
    new_boxes[:, 1] = H - boxes[:, 3]
    new_boxes[:, 3] = H - boxes[:, 1]
    out["boxes"] = new_boxes
    return out


def _merge_predictions(
    preds: List[Dict[str, torch.Tensor]],
    iou_thr: float,
) -> Dict[str, torch.Tensor]:
    """Concatenate predictions from multiple passes and run class-wise NMS."""
    boxes = torch.cat([p["boxes"] for p in preds], dim=0)
    scores = torch.cat([p["scores"] for p in preds], dim=0)
    labels = torch.cat([p["labels"] for p in preds], dim=0)
    masks = torch.cat([p["masks"] for p in preds], dim=0)
    if boxes.numel() == 0:
        return {"boxes": boxes, "scores": scores, "labels": labels, "masks": masks}

    keep_chunks = []
    for cls in labels.unique():
        idx = (labels == cls).nonzero(as_tuple=True)[0]
        keep = nms(boxes[idx], scores[idx], iou_thr)
        keep_chunks.append(idx[keep])
    keep = torch.cat(keep_chunks)
    return {
        "boxes": boxes[keep],
        "scores": scores[keep],
        "labels": labels[keep],
        "masks": masks[keep],
    }


@torch.no_grad()
def predict_one(
    model: torch.nn.Module,
    image_path: str,
    device: torch.device,
    tta: str = "none",
    tta_iou: float = 0.5,
):
    image = _read_rgb(image_path)
    h, w = image.shape[:2]
    img_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    img_t = img_t.to(device)

    preds: List[Dict[str, torch.Tensor]] = [_forward_one(model, img_t)]

    if tta in ("hflip", "flip4"):
        preds.append(_flip_pred_h(_forward_one(model, img_t.flip(-1)), w))
    if tta == "flip4":
        preds.append(_flip_pred_v(_forward_one(model, img_t.flip(-2)), h))
        preds.append(
            _flip_pred_v(
                _flip_pred_h(_forward_one(model, img_t.flip(-1).flip(-2)), w), h
            )
        )

    if len(preds) == 1:
        return preds[0], (h, w)
    return _merge_predictions(preds, tta_iou), (h, w)


def boxes_xyxy_to_xywh(box: np.ndarray) -> List[float]:
    x1, y1, x2, y2 = box.tolist()
    return [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model = build_maskrcnn(
        num_classes=5,
        backbone_name=args.backbone,
        pretrained_backbone=False,  # weights come from the checkpoint
        anchor_sizes=tuple(args.anchor_sizes),
        aspect_ratios=tuple(args.aspect_ratios),
        min_size=args.min_size,
        max_size=args.max_size,
    ).to(device)
    load_checkpoint(model, args.checkpoint, map_location=str(device))
    model.eval()

    index = load_test_index(args.data_root)
    test_dir = os.path.join(args.data_root, "test_release")
    if not os.path.isdir(test_dir):
        # Some releases ship the folder simply as ``test/``.
        test_dir = os.path.join(args.data_root, "test")

    results: List[Dict] = []
    for entry in tqdm(index, desc="inference"):
        file_name = entry["file_name"]
        image_id = int(entry["id"])
        img_path = os.path.join(test_dir, file_name)
        if not os.path.isfile(img_path):
            print(f"[warn] missing test image: {img_path}")
            continue

        outputs, (h, w) = predict_one(
            model,
            img_path,
            device,
            tta=args.tta,
            tta_iou=args.tta_iou,
        )

        boxes = outputs["boxes"].numpy()
        scores = outputs["scores"].numpy()
        labels = outputs["labels"].numpy()
        masks = outputs["masks"].numpy()  # [N, 1, H, W] float

        for i in range(len(scores)):
            score = float(scores[i])
            if not np.isfinite(score) or score < args.score_thr:
                continue
            if not np.all(np.isfinite(boxes[i])):
                continue
            mask = masks[i, 0] >= args.mask_thr
            if mask.sum() == 0:
                continue

            rle = encode_mask_rle(mask)
            result = {
                "image_id": image_id,
                "category_id": int(labels[i]),
                "bbox": boxes_xyxy_to_xywh(boxes[i]),
                "score": score,
                "segmentation": {
                    "size": [int(h), int(w)],
                    "counts": rle["counts"],
                },
            }
            results.append(result)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f)
    print(f"[info] wrote {len(results)} predictions -> {args.output}")


if __name__ == "__main__":
    main()
