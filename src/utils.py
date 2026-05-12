"""Utility helpers for HW3 instance segmentation.

Functions:
    encode_mask_rle: convert a 2-D binary numpy mask to a COCO RLE dict that
        can be JSON-serialized.
    collate_fn: pass-through collate for torchvision detection models.
    count_trainable_parameters: sum trainable params of a model.
    set_seed: reproducible seeding for python / numpy / torch.
"""

from __future__ import annotations

import os
import random
from typing import Any, Iterable, List, Tuple

import numpy as np
import torch
from pycocotools import mask as mask_utils


def encode_mask_rle(binary_mask: np.ndarray) -> dict:
    """Encode a 2-D binary mask to a COCO-format RLE dict.

    The COCO API returns ``counts`` as ``bytes``; we decode it to UTF-8 so
    the dict can be dumped to JSON.

    Args:
        binary_mask: H x W array, dtype bool / uint8 / int with values {0, 1}.

    Returns:
        Dict with keys ``size`` (``[H, W]``) and ``counts`` (str).
    """
    if binary_mask.dtype != np.uint8:
        binary_mask = binary_mask.astype(np.uint8)
    # Fortran-order is required by pycocotools.mask.encode.
    binary_mask = np.asfortranarray(binary_mask)
    rle = mask_utils.encode(binary_mask)
    rle["counts"] = rle["counts"].decode("utf-8")
    rle["size"] = list(rle["size"])
    return rle


def collate_fn(batch: Iterable[Tuple[torch.Tensor, dict]]):
    """Default collate for torchvision detection (variable-size targets)."""
    return tuple(zip(*batch))


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Total number of trainable parameters in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed: int) -> None:
    """Seed python, numpy, and torch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def list_image_dirs(train_root: str) -> List[str]:
    """Return sorted directory names under ``train_root`` (one folder per image)."""
    return sorted(
        d for d in os.listdir(train_root)
        if os.path.isdir(os.path.join(train_root, d))
    )


def safe_load_state_dict(model: torch.nn.Module, ckpt: dict) -> None:
    """Load ``ckpt['model']`` (or ``ckpt`` itself) into ``model`` strictly."""
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)


def to_device(obj: Any, device: torch.device):
    """Recursively move tensors / lists / dicts to ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, list):
        return [to_device(x, device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(to_device(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    return obj
