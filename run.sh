#!/usr/bin/env bash
set -e

# ví dụ chạy nhẹ cho GPU 4GB
python -m vision_app.main \
  --yolo-weights yolov8s-worldv2.pt \
  --sam-ckpt MobileSAM/weights/mobile_sam.pt \
  --sam-type vit_t \
  --imgsz 512 \
  --conf 0.20 \
  --iou 0.70 \
  --max-det 50 \
  --topk 10 \
  --yolo-every 1 \
  --sam-every 1 \
  --box3d-every 1 \
  --track-iou-thr 0.45 \
  --bbox-smooth-alpha 0.55


