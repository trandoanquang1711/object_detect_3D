#!/usr/bin/env bash
set -e

python -m vision_app.main \
  --yolo-weights yolov8s-worldv2.pt \
  --sam-ckpt MobileSAM/weights/mobile_sam.pt \
  --sam-type vit_t \
  --imgsz 512 \
  --conf 0.38 \
  --iou 0.50 \
  --max-det 20 \
  --topk 3 \
  --yolo-every 1 \
  --sam-every 1 \
  --box3d-every 2 \
  --track-iou-thr 0.45 \
  --track-max-age 20 \
  --bbox-smooth-alpha 0.65 \
  --keep-iou-min 0.15 \
  --keep-dist-px 140 \
  --min-mask-area 1200 \
  --mask-erode-px 2
