"""
Training entry point for the HW3 instance-segmentation task.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, Iterable

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import (
    CellInstanceDataset,
    TrainTransforms,
    split_train_val,
)
from .model import build_maskrcnn
from .utils import (
    collate_fn,
    count_trainable_parameters,
    set_seed,
    to_device,
)

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HW3 Mask R-CNN training")
    p.add_argument(
        "--data_root", type=str, required=True, help="Path to hw3_data_release/"
    )
    p.add_argument("--output_dir", type=str, default="./checkpoints")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--optimizer", type=str, default="adamw", choices=["sgd", "adamw"])
    p.add_argument("--lr_warmup_epochs", type=int, default=1)
    p.add_argument("--lr_step_size", type=int, default=10)
    p.add_argument("--lr_gamma", type=float, default=0.1)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--amp",
        action="store_true",
        help="Use mixed precision (recommended for 11GB GPUs).",
    )
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--print_freq", type=int, default=20)
    p.add_argument("--min_size", type=int, default=800)
    p.add_argument("--max_size", type=int, default=1333)
    p.add_argument(
        "--max_image_side",
        type=int,
        default=800,
        help=(
            "Pre-resize image+masks on CPU so the longest side fits this many "
            "pixels. Prevents OOM in torchvision's GPU-side mask interpolate "
            "for large images with many instances. Set to 0 to disable."
        ),
    )
    # ---- B-package flags ----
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
        help="FPN backbone. resnext101_32x8d gives ~+2-4 AP at 2x cost.",
    )
    p.add_argument(
        "--anchor_sizes",
        type=int,
        nargs=5,
        default=[16, 32, 64, 128, 256],
        help="Five anchor scales (one per FPN level). Defaults are tuned "
        "for small cells (half of the COCO defaults).",
    )
    p.add_argument(
        "--aspect_ratios",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0],
    )
    p.add_argument(
        "--crop_size",
        type=int,
        default=0,
        help="If >0, use random square crops of this size during training "
        "INSTEAD of feeding the whole (potentially resized) image. "
        "Better for high-resolution data because details are preserved.",
    )
    p.add_argument(
        "--multi_scale",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of min_size values; torchvision picks one at "
        "random each forward pass. e.g. --multi_scale 640 720 800 880 960",
    )
    p.add_argument(
        "--trainable_layers",
        type=int,
        default=3,
        help="Number of last ResNet stages to fine-tune (1-5).",
    )
    p.add_argument(
        "--lr_scheduler",
        type=str,
        default="step",
        choices=["step", "cosine"],
    )
    p.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Disable ImageNet pretrained weights.",
    )
    p.add_argument(
        "--no_v2",
        action="store_true",
        help="(Kept for CLI compatibility — current model factory is "
        "backbone-based and ignores this flag.)",
    )
    p.add_argument("--resume", type=str, default=None)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Train / validate loops
# ---------------------------------------------------------------------------


def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loader: Iterable,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int,
    grad_clip: float,
    use_amp: bool,
    print_freq: int,
) -> Dict[str, float]:
    model.train()
    running: Dict[str, float] = {}
    n_steps = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [train]", leave=False)
    for step, (images, targets) in enumerate(pbar):
        images = list(img.to(device, non_blocking=True) for img in images)
        targets = [to_device(t, device) for t in targets]

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss_dict}")

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        running["loss"] = running.get("loss", 0.0) + float(loss.item())
        for k, v in loss_dict.items():
            running[k] = running.get(k, 0.0) + float(v.item())
        n_steps += 1

        if step % print_freq == 0:
            pbar.set_postfix(loss=f"{loss.item():.3f}")

    return {k: v / max(1, n_steps) for k, v in running.items()}


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: Iterable,
    device: torch.device,
) -> Dict[str, float]:
    """Compute the mean Mask R-CNN training loss on the validation set.

    torchvision returns the loss dict only when ``model.train()`` is active
    AND targets are passed. We therefore call the model in train mode but
    disable gradients so weights are unchanged.
    """
    model.train()  # required to get loss dict
    running: Dict[str, float] = {}
    n = 0
    for images, targets in tqdm(loader, desc="Validate", leave=False):
        images = list(img.to(device, non_blocking=True) for img in images)
        targets = [to_device(t, device) for t in targets]
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        running["loss"] = running.get("loss", 0.0) + float(loss.item())
        for k, v in loss_dict.items():
            running[k] = running.get(k, 0.0) + float(v.item())
        n += 1
    return {k: v / max(1, n) for k, v in running.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[info] using device: {device}")

    # ---- Data ----
    train_names, val_names = split_train_val(
        args.data_root, val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"[info] {len(train_names)} train / {len(val_names)} val images")

    train_transforms = TrainTransforms(
        crop_size=args.crop_size if args.crop_size > 0 else None,
    )
    # When using random crops we no longer want the dataset's max-side resize
    # (it would shrink images BEFORE cropping, killing the resolution gain).
    train_max_side = (
        None
        if args.crop_size > 0
        else (args.max_image_side if args.max_image_side > 0 else None)
    )
    val_max_side = args.max_image_side if args.max_image_side > 0 else None

    train_set = CellInstanceDataset(
        args.data_root,
        train_names,
        train=True,
        transforms=train_transforms,
        max_image_side=train_max_side,
    )
    val_set = CellInstanceDataset(
        args.data_root,
        val_names,
        train=False,
        transforms=None,
        max_image_side=val_max_side,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # ---- Model ----
    min_size_arg = args.multi_scale if args.multi_scale else args.min_size
    model = build_maskrcnn(
        num_classes=5,
        backbone_name=args.backbone,
        pretrained_backbone=not args.no_pretrained,
        anchor_sizes=tuple(args.anchor_sizes),
        aspect_ratios=tuple(args.aspect_ratios),
        min_size=min_size_arg,
        max_size=args.max_size,
        trainable_backbone_layers=args.trainable_layers,
    ).to(device)
    n_params = count_trainable_parameters(model)
    print(f"[info] trainable parameters: {n_params / 1e6:.2f} M")
    if n_params > 200_000_000:
        raise RuntimeError(f"Model has {n_params:,} trainable params (>200M limit).")

    # ---- Optimizer / scheduler ----
    params = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            params,
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(
            params,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

    if args.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs - args.lr_warmup_epochs),
            eta_min=args.lr * 1e-2,
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=args.lr_step_size,
            gamma=args.lr_gamma,
        )
    warmup = (
        torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1e-3,
            total_iters=args.lr_warmup_epochs,
        )
        if args.lr_warmup_epochs > 0
        else None
    )

    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    # ---- Resume ----
    start_epoch = 0
    best_val = math.inf
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val = ckpt.get("best_val", math.inf)
        print(f"[info] resumed from {args.resume} @ epoch {start_epoch}")

    # ---- Train ----
    history = []
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_stats = train_one_epoch(
            model,
            optimizer,
            train_loader,
            device,
            scaler,
            epoch,
            args.grad_clip,
            args.amp,
            args.print_freq,
        )
        if warmup is not None and epoch < args.lr_warmup_epochs:
            warmup.step()
        else:
            scheduler.step()

        val_stats = validate(model, val_loader, device)
        elapsed = time.time() - t0

        log = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "time_sec": elapsed,
            **{f"train/{k}": v for k, v in train_stats.items()},
            **{f"val/{k}": v for k, v in val_stats.items()},
        }
        history.append(log)
        print(
            f"[epoch {epoch:03d}] "
            f"lr={log['lr']:.2e} "
            f"train_loss={train_stats['loss']:.3f} "
            f"val_loss={val_stats['loss']:.3f} "
            f"({elapsed:.1f}s)"
        )

        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "args": vars(args),
            "best_val": best_val,
        }
        torch.save(ckpt, os.path.join(args.output_dir, "model_last.pth"))
        if val_stats["loss"] < best_val:
            best_val = val_stats["loss"]
            ckpt["best_val"] = best_val
            torch.save(ckpt, os.path.join(args.output_dir, "model_best.pth"))
            print(f"[info] new best (val_loss={best_val:.3f}) saved.")

        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
