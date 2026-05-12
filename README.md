# NYCU Visual Recognition using Deep Learning 2026 — HW3

- **Student ID**: 314553046
- **Name**: 朱心慈

## Introduction

This homework tackles **instance segmentation** on a colored medical-image
dataset that contains four cell types (`class1`, `class2`, `class3`, `class4`).
Given an input image, the model must output a tight bounding box, a class
label, a confidence score, and a binary mask for every individual cell.

The implementation is based on **Mask R-CNN** (He *et al.*, 2017) with a
**ResNet-50 + FPN** backbone initialized from ImageNet pretrained weights,
provided by `torchvision`. The two-stage design (RPN + RoIAlign + parallel
classification / box / mask heads) is a strong, well-documented baseline that
fits comfortably under the 200 M trainable-parameter budget required by the
assignment.

Submissions follow the COCO instance-segmentation format and use **RLE**
(run-length encoding) for masks, evaluated with **AP@IoU=0.50**.

## Repository Structure

```
HW3/
├── hw3_data_release/                  # dataset (NOT committed)
│   ├── train/<image_name>/
│   │   ├── image.tif                  # H x W x 3 RGB
│   │   ├── class1.tif                 # H x W   (uint pixel = instance id)
│   │   ├── class2.tif                 # may or may not exist
│   │   ├── class3.tif
│   │   └── class4.tif
│   ├── test_release/<image_name>.tif
│   └── test_image_name_to_ids.json
├── src/
│   ├── dataset.py                     # CellDataset + transforms
│   ├── model.py                       # build_maskrcnn(num_classes, ...)
│   ├── train.py                       # training entry point
│   ├── inference.py                   # writes test-results.json
│   └── utils.py                       # RLE helpers, collate_fn, etc.
├── requirements.txt
└── README.md
```

## Environment Setup


```bash
# Create env (conda example)
conda create -n hw3 python=3.10 -y
conda activate hw3

# Install PyTorch matching your CUDA. Example for CUDA 11.8:
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118

# Other deps
pip install -r requirements.txt
```

## Usage

### 1. Training

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python -m src.train \
    --data_root ./hw3_data_release \
    --output_dir ./checkpoints_v3 \
    --backbone resnext101_32x8d \
    --anchor_sizes 16 32 64 128 256 \
    --max_image_side 800 \
    --min_size 800 --max_size 1024 \
    --batch_size 4 --epochs 30 --lr 1e-4 --amp \
    --lr_scheduler cosine --lr_warmup_epochs 2
```

### 2. Inference & Submission

```bash
python -m src.inference \
    --data_root ./hw3_data_release \
    --checkpoint ./checkpoints_v3/model_best.pth \
    --output ./test-results.json \
    --backbone resnext101_32x8d \
    --anchor_sizes 16 32 64 128 256 \
    --min_size 800 --max_size 1024 \
    --tta hflip
```

### 3. Sanity-checking parameter budget

The training script logs the trainable-parameter count at startup; the
`Mask R-CNN + ResNet101_32x8d` head used here has **106.60 M** parameters,
well within the 200 M budget.

## Performance Snapshot

Public CodaBench leaderboard, ranked **3rd** at the time of submission.

| Run | Backbone         | Anchors    | Aug                                                    | TTA   | Public AP@50 | Trainable params |
| --- | ---------------- | ---------- | ------------------------------------------------------ | ----- | -----------: | ---------------: |
| V1  | ResNet50-FPN-v2  | 32–512     | flip + rot90                                           | none  |       0.4178 |            ~46 M |
| V2  | ResNeXt101-32x8d | 8–128      | flip + rot90 + photometric + random crop + multi-scale | flip4 |       0.2394 |           ~107 M |
| V3  | ResNeXt101-32x8d | **16–256** | flip + rot90 + **photometric**                         | hflip |   **0.6195** |           ~107 M |

V2 was a negative result: aggressive random-crop training on a dataset with
highly variable image sizes (112×326 to 1731×1772) corrupted the training
distribution. V3 dropped the crop, kept the upgraded backbone + photometric
augmentation, and recovered with a +20 AP gain over V1.

![alt text](image.png)

## References

1. He, K., Gkioxari, G., Dollár, P., & Girshick, R. (2017). *Mask R-CNN.* ICCV.
2. Lin, T.-Y. *et al.* (2017). *Feature Pyramid Networks for Object Detection.* CVPR.
3. He, K. *et al.* (2016). *Deep Residual Learning for Image Recognition.* CVPR.
4. Xie, S. *et al.* (2017). *Aggregated Residual Transformations for Deep Neural
   Networks (ResNeXt).* CVPR.
5. torchvision maintainers. `torchvision.models.detection.maskrcnn_resnet50_fpn`.
   <https://pytorch.org/vision/stable/models/mask_rcnn.html>
