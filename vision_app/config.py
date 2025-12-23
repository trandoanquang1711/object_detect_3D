import argparse
from dataclasses import dataclass
from typing import Optional


@dataclass
class Cfg:
    # models
    yolo_weights: str
    sam_type: str
    sam_ckpt: str

    # yolo params
    imgsz: int
    conf: float
    iou: float
    max_det: int
    topk: int

    # update schedules
    yolo_every: int
    sam_every: int
    box3d_every: int
    miss_max: int

    # tracking
    track_iou_thr: float
    track_max_age: int
    bbox_smooth_alpha: float
    keep_iou_min: float

    # depth / geometry
    min_mask_area: int
    depth_min_m: float
    depth_max_m: float
    depth_win: int
    aabb_max_points: int
    mask_keep_largest: bool
    mask_erode_px: int

    # 3D box stability
    obb_min_points: int
    extent_min_m: float
    extent_max_m: float
    box3d_alpha: float
    box3d_rot_alpha: float
    corner2d_alpha: float

    # pseudo-3D (all detections)
    p3d_depth_stride: int
    p3d_alpha_ema: float
    p3d_face_alpha: float

    # rendering
    draw_2d: bool

    # robotics
    extrinsics_json: Optional[str]

    # logging
    print_every: int
    keep_dist_px: int


def parse_args() -> Cfg:
    ap = argparse.ArgumentParser()

    # models
    ap.add_argument("--yolo-weights", default="yolov8n-worldv2.pt")
    ap.add_argument("--sam-type", default="vit_t")
    ap.add_argument("--sam-ckpt", required=True)

    # yolo
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--iou", type=float, default=0.70)
    ap.add_argument("--max-det", type=int, default=50)
    ap.add_argument("--topk", type=int, default=3)

    # update schedules
    ap.add_argument("--yolo-every", type=int, default=2)
    ap.add_argument("--sam-every", type=int, default=4)
    ap.add_argument("--box3d-every", type=int, default=4)
    ap.add_argument("--miss-max", type=int, default=20)

    # tracking
    ap.add_argument("--track-iou-thr", type=float, default=0.35)
    ap.add_argument("--track-max-age", type=int, default=15)
    ap.add_argument("--bbox-smooth-alpha", type=float, default=0.45)
    ap.add_argument("--keep-iou-min", type=float, default=0.12)

    # depth / geometry
    ap.add_argument("--min-mask-area", type=int, default=0)
    ap.add_argument("--depth-min-m", type=float, default=0.15)
    ap.add_argument("--depth-max-m", type=float, default=3.0)
    ap.add_argument("--depth-win", type=int, default=3)
    ap.add_argument("--aabb-max-points", type=int, default=2000)
    ap.add_argument(
        "--mask-no-keep-largest",
        action="store_true",
        help="Disable keeping only the largest connected component (default keeps largest)",
    )
    ap.add_argument("--mask-erode-px", type=int, default=2)

    # 3D stability
    ap.add_argument("--obb-min-points", type=int, default=80)
    ap.add_argument("--extent-min-m", type=float, default=0.01)
    ap.add_argument("--extent-max-m", type=float, default=1.50)
    ap.add_argument("--box3d-alpha", type=float, default=0.20)
    ap.add_argument("--box3d-rot-alpha", type=float, default=0.12)
    ap.add_argument("--corner2d-alpha", type=float, default=0.35)

    # pseudo-3d for all
    ap.add_argument("--p3d-depth-stride", type=int, default=4)
    ap.add_argument("--p3d-alpha-ema", type=float, default=0.35)
    ap.add_argument("--p3d-face-alpha", type=float, default=0.28)

    # rendering
    ap.add_argument("--draw-2d", action="store_true", help="also draw 2D rectangles (debug)")

    # robotics
    ap.add_argument(
        "--extrinsics-json",
        type=str,
        default=None,
        help="Optional: JSON 4x4 transform T_base_cam to output pose in robot base frame",
    )
    ap.add_argument("--keep-dist-px", type=int, default=120)

    # logging
    ap.add_argument("--print-every", type=int, default=0, help="print JSON pose every N frames (0=off)")

    a = ap.parse_args()

    return Cfg(
        yolo_weights=a.yolo_weights,
        sam_type=a.sam_type,
        sam_ckpt=a.sam_ckpt,

        imgsz=int(a.imgsz),
        conf=float(a.conf),
        iou=float(a.iou),
        max_det=int(a.max_det),
        topk=int(a.topk),

        yolo_every=max(1, int(a.yolo_every)),
        sam_every=max(1, int(a.sam_every)),
        box3d_every=max(1, int(a.box3d_every)),
        miss_max=max(1, int(a.miss_max)),

        track_iou_thr=float(max(0.0, min(0.95, a.track_iou_thr))),
        track_max_age=max(1, int(a.track_max_age)),
        bbox_smooth_alpha=float(max(0.0, min(0.95, a.bbox_smooth_alpha))),
        keep_iou_min=float(max(0.0, min(0.95, a.keep_iou_min))),

        min_mask_area=max(0, int(a.min_mask_area)),
        depth_min_m=float(a.depth_min_m),
        depth_max_m=float(a.depth_max_m),
        depth_win=max(1, int(a.depth_win)),
        aabb_max_points=max(300, int(a.aabb_max_points)),
        mask_keep_largest=not bool(a.mask_no_keep_largest),
        mask_erode_px=max(0, int(a.mask_erode_px)),

        obb_min_points=max(10, int(a.obb_min_points)),
        extent_min_m=float(max(0.0, a.extent_min_m)),
        extent_max_m=float(max(0.01, a.extent_max_m)),
        box3d_alpha=float(max(0.0, min(0.95, a.box3d_alpha))),
        box3d_rot_alpha=float(max(0.0, min(0.95, a.box3d_rot_alpha))),
        corner2d_alpha=float(max(0.0, min(0.95, a.corner2d_alpha))),

        p3d_depth_stride=max(1, int(a.p3d_depth_stride)),
        p3d_alpha_ema=float(max(0.0, min(0.95, a.p3d_alpha_ema))),
        p3d_face_alpha=float(max(0.0, min(0.95, a.p3d_face_alpha))),

        draw_2d=bool(a.draw_2d),
        extrinsics_json=a.extrinsics_json,
        print_every=max(0, int(a.print_every)),
        keep_dist_px=int(a.keep_dist_px),

    )
