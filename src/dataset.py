"""Dataset module for the HW3 cell instance-segmentation task.

Each training sample lives in ``train/<image_name>/`` and contains:

* ``image.tif`` — H x W x 3 RGB image.
* ``classN.tif`` — H x W single-channel mask where every distinct *non-zero*
  pixel value identifies one instance of class ``N`` (1-indexed in the data,
  but stored as labels 1..4 because torchvision reserves label 0 for
  background).

The dataset returns ``(image_tensor, target_dict)`` tuples in the format
expected by :class:`torchvision.models.detection.MaskRCNN`.
"""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

# Files that may be present per image folder.
DEFAULT_CLASS_FILES: Tuple[str, ...] = (
    "class1.tif",
    "class2.tif",
    "class3.tif",
    "class4.tif",
)
NUM_CLASSES_WITH_BG = 1 + 4  # background + 4 cell classes


def _read_rgb(path: str) -> np.ndarray:
    """Read a TIFF image, return uint8 H x W x 3 RGB."""
    img = tifffile.imread(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.ndim == 3 and img.shape[-1] == 4:
        img = img[..., :3]
    elif img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[-1] not in (3, 4):
        # Channel-first -> channel-last
        img = np.transpose(img, (1, 2, 0))[..., :3]
    if img.dtype != np.uint8:
        # Scale to 0-255 if mask-like high-bit depth.
        img = img.astype(np.float32)
        img -= img.min()
        if img.max() > 0:
            img /= img.max()
        img = (img * 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def _read_label_mask(path: str) -> np.ndarray:
    """Read a class mask as a 2-D integer array (uint pixel = instance id)."""
    m = tifffile.imread(path)
    if m.ndim == 3:
        m = m[..., 0]
    return m.astype(np.int32)


def _masks_to_boxes(masks: np.ndarray) -> np.ndarray:
    """Compute (x1, y1, x2, y2) bounding boxes from binary masks.

    Args:
        masks: ``[N, H, W]`` array of {0, 1}.

    Returns:
        ``[N, 4]`` float32 boxes.
    """
    n = masks.shape[0]
    boxes = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        ys, xs = np.where(masks[i])
        if xs.size == 0:
            continue
        boxes[i] = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    return boxes


def _resize_to_max_side(
    image: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
    boxes: np.ndarray,
    max_side: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Downsample image and per-instance masks so the longest edge fits in
    ``max_side`` pixels. Boxes are recomputed from the resized masks; any
    instance whose mask becomes degenerate (empty / zero-area box) is dropped.

    Image uses INTER_AREA (correct for downscaling); masks use INTER_NEAREST
    to preserve label integrity. No-op if the image already fits.
    """
    h, w = image.shape[:2]
    long_side = max(h, w)
    if max_side <= 0 or long_side <= max_side:
        return image, masks, labels, boxes

    scale = max_side / long_side
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if masks.shape[0] == 0:
        masks = np.zeros((0, new_h, new_w), dtype=np.uint8)
        boxes = np.zeros((0, 4), dtype=np.float32)
        return image, masks, labels, boxes

    resized = np.zeros((masks.shape[0], new_h, new_w), dtype=np.uint8)
    for i in range(masks.shape[0]):
        resized[i] = cv2.resize(
            masks[i], (new_w, new_h), interpolation=cv2.INTER_NEAREST,
        )
    boxes = _masks_to_boxes(resized)
    keep = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & (resized.reshape(resized.shape[0], -1).sum(axis=1) >= 2)
    )
    return image, resized[keep], labels[keep], boxes[keep]


class CellInstanceDataset(Dataset):
    """Instance-segmentation dataset for the HW3 cell images."""

    def __init__(
        self,
        data_root: str,
        image_names: Sequence[str],
        train: bool = True,
        class_files: Sequence[str] = DEFAULT_CLASS_FILES,
        transforms: Optional[Callable] = None,
        max_image_side: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.train_dir = os.path.join(data_root, "train")
        self.image_names: List[str] = list(image_names)
        self.train = train
        self.class_files = tuple(class_files)
        self.transforms = transforms
        # If set (>0), images and masks are downsampled in __getitem__ so the
        # longest side equals ``max_image_side``. Critical on small GPUs
        # because torchvision's input transform converts target masks to
        # float32 at original resolution -> can blow up VRAM on big images.
        self.max_image_side = max_image_side

    def __len__(self) -> int:
        return len(self.image_names)

    def _load_targets(
        self, sample_dir: str, height: int, width: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build per-instance masks, labels and boxes for a sample."""
        all_masks: List[np.ndarray] = []
        all_labels: List[int] = []

        for cls_file in self.class_files:
            cls_idx = int(cls_file.replace("class", "").replace(".tif", ""))
            path = os.path.join(sample_dir, cls_file)
            if not os.path.exists(path):
                continue
            label_map = _read_label_mask(path)
            if label_map.shape != (height, width):
                continue
            unique_ids = np.unique(label_map)
            unique_ids = unique_ids[unique_ids != 0]
            for inst_id in unique_ids:
                m = (label_map == inst_id).astype(np.uint8)
                if m.sum() < 2:
                    continue
                all_masks.append(m)
                all_labels.append(cls_idx)

        if len(all_masks) == 0:
            masks = np.zeros((0, height, width), dtype=np.uint8)
            labels = np.zeros((0,), dtype=np.int64)
            boxes = np.zeros((0, 4), dtype=np.float32)
        else:
            masks = np.stack(all_masks, axis=0)
            labels = np.asarray(all_labels, dtype=np.int64)
            boxes = _masks_to_boxes(masks)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            masks = masks[keep]
            labels = labels[keep]
            boxes = boxes[keep]
        return masks, labels, boxes

    def __getitem__(self, idx: int):
        name = self.image_names[idx]
        sample_dir = os.path.join(self.train_dir, name)
        image = _read_rgb(os.path.join(sample_dir, "image.tif"))
        h, w = image.shape[:2]
        masks, labels, boxes = self._load_targets(sample_dir, h, w)

        if self.max_image_side is not None and self.max_image_side > 0:
            image, masks, labels, boxes = _resize_to_max_side(
                image, masks, labels, boxes, self.max_image_side,
            )

        if self.transforms is not None:
            image, boxes, masks, labels = self.transforms(
                image, boxes, masks, labels
            )

        img_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.as_tensor(masks, dtype=torch.uint8),
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": torch.as_tensor(
                (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                if boxes.shape[0] else np.zeros((0,), dtype=np.float32),
                dtype=torch.float32,
            ),
            "iscrowd": torch.zeros((labels.shape[0],), dtype=torch.int64),
        }
        return img_tensor, target


# ---------------------------------------------------------------------------
# Augmentations
# ---------------------------------------------------------------------------


def _photometric_jitter(
    image: np.ndarray,
    brightness: float,
    contrast: float,
    saturation: float,
    hue: float,
    blur_prob: float,
) -> np.ndarray:
    """Histology-friendly color jitter on a uint8 RGB image.

    Random brightness / contrast in RGB, then random saturation / hue in HSV,
    then optional Gaussian blur.
    """
    img = image.astype(np.float32)
    if brightness > 0:
        f = 1.0 + np.random.uniform(-brightness, brightness)
        img *= f
    if contrast > 0:
        f = 1.0 + np.random.uniform(-contrast, contrast)
        mean = img.mean(axis=(0, 1), keepdims=True)
        img = (img - mean) * f + mean
    img = np.clip(img, 0, 255).astype(np.uint8)

    if saturation > 0 or hue > 0:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        if saturation > 0:
            f = 1.0 + np.random.uniform(-saturation, saturation)
            hsv[..., 1] = np.clip(hsv[..., 1] * f, 0, 255)
        if hue > 0:
            shift = np.random.uniform(-hue, hue) * 180.0
            hsv[..., 0] = (hsv[..., 0] + shift) % 180.0
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8),
                           cv2.COLOR_HSV2RGB)

    if blur_prob > 0 and np.random.rand() < blur_prob:
        sigma = np.random.uniform(0.1, 1.5)
        img = cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=sigma)

    return np.ascontiguousarray(img)


def _random_crop(
    image: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
    boxes: np.ndarray,
    crop_size: int,
    min_visibility: float = 0.3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Random square crop. Pads with zeros if the image is smaller.

    Instances kept only if at least ``min_visibility`` of their original
    pixel count remains inside the crop and the cropped mask has >=2
    foreground pixels.
    """
    h, w = image.shape[:2]
    pad_h = max(0, crop_size - h)
    pad_w = max(0, crop_size - w)
    if pad_h or pad_w:
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)),
                       mode="constant")
        if masks.shape[0]:
            masks = np.pad(masks, ((0, 0), (0, pad_h), (0, pad_w)),
                           mode="constant")
        h, w = image.shape[:2]

    y0 = np.random.randint(0, h - crop_size + 1)
    x0 = np.random.randint(0, w - crop_size + 1)
    image = np.ascontiguousarray(
        image[y0:y0 + crop_size, x0:x0 + crop_size, :]
    )

    if masks.shape[0] == 0:
        return (
            image,
            np.zeros((0, crop_size, crop_size), dtype=np.uint8),
            labels,
            np.zeros((0, 4), dtype=np.float32),
        )

    orig_sums = masks.reshape(masks.shape[0], -1).sum(axis=1).astype(np.float32)
    cropped = np.ascontiguousarray(
        masks[:, y0:y0 + crop_size, x0:x0 + crop_size]
    )
    new_sums = cropped.reshape(cropped.shape[0], -1).sum(axis=1).astype(np.float32)
    visibility = np.where(orig_sums > 0, new_sums / orig_sums, 0.0)
    keep = (new_sums >= 2) & (visibility >= min_visibility)
    cropped = cropped[keep]
    labels = labels[keep]
    if cropped.shape[0]:
        boxes = _masks_to_boxes(cropped)
    else:
        boxes = np.zeros((0, 4), dtype=np.float32)
    return image, cropped, labels, boxes


class TrainTransforms:
    """Geometric + photometric augmentation for histology cells.

    Pipeline order: random crop -> H/V flip -> rot90 -> photometric jitter.
    """

    def __init__(
        self,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.5,
        rot90_prob: float = 0.5,
        photometric: bool = True,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.3,
        hue: float = 0.05,
        blur_prob: float = 0.2,
        crop_size: Optional[int] = None,
        crop_min_visibility: float = 0.3,
    ) -> None:
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.rot90_prob = rot90_prob
        self.photometric = photometric
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue
        self.blur_prob = blur_prob
        self.crop_size = crop_size
        self.crop_min_visibility = crop_min_visibility

    def __call__(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
    ):
        if self.crop_size is not None and self.crop_size > 0:
            image, masks, labels, boxes = _random_crop(
                image, masks, labels, boxes,
                self.crop_size, self.crop_min_visibility,
            )

        h, w = image.shape[:2]

        if np.random.rand() < self.hflip_prob:
            image = np.ascontiguousarray(image[:, ::-1, :])
            if masks.shape[0]:
                masks = np.ascontiguousarray(masks[:, :, ::-1])
                x1 = boxes[:, 0].copy()
                x2 = boxes[:, 2].copy()
                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1

        if np.random.rand() < self.vflip_prob:
            image = np.ascontiguousarray(image[::-1, :, :])
            if masks.shape[0]:
                masks = np.ascontiguousarray(masks[:, ::-1, :])
                y1 = boxes[:, 1].copy()
                y2 = boxes[:, 3].copy()
                boxes[:, 1] = h - y2
                boxes[:, 3] = h - y1

        if np.random.rand() < self.rot90_prob and h == w:
            k = np.random.randint(1, 4)
            image = np.ascontiguousarray(np.rot90(image, k=k, axes=(0, 1)))
            if masks.shape[0]:
                masks = np.ascontiguousarray(np.rot90(masks, k=k, axes=(1, 2)))
                boxes = _masks_to_boxes(masks)

        if self.photometric:
            image = _photometric_jitter(
                image,
                self.brightness, self.contrast,
                self.saturation, self.hue, self.blur_prob,
            )

        return image, boxes, masks, labels


# ---------------------------------------------------------------------------
# Splitting helpers
# ---------------------------------------------------------------------------


def split_train_val(
    data_root: str,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Deterministic train / val split based on alphabetical image folder names."""
    train_dir = os.path.join(data_root, "train")
    names = sorted(
        d for d in os.listdir(train_dir)
        if os.path.isdir(os.path.join(train_dir, d))
    )
    rng = np.random.default_rng(seed)
    indices = np.arange(len(names))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(names) * val_ratio)))
    val_idx = set(indices[:n_val].tolist())
    train_names = [names[i] for i in range(len(names)) if i not in val_idx]
    val_names = [names[i] for i in range(len(names)) if i in val_idx]
    return train_names, val_names
