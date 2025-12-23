from typing import Optional, Tuple, List, Dict, Any
import numpy as np
import cv2

BOX_EDGES = [
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

def overlay_mask(image_bgr: np.ndarray, mask_bool: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    out = image_bgr.copy()
    mask_u8 = (mask_bool.astype(np.uint8) * 255)
    colored = np.zeros_like(out)
    colored[:, :, 1] = mask_u8
    return cv2.addWeighted(out, 1.0, colored, alpha, 0)

def _draw_3d_wireframe(vis: np.ndarray, corners_uv: List[Optional[Tuple[int, int]]], color=(0, 0, 255), thickness: int = 2):
    if corners_uv is None or len(corners_uv) != 8:
        return
    h, w = vis.shape[:2]
    rect = (0, 0, w - 1, h - 1)
    for i, j in BOX_EDGES:
        p1 = corners_uv[i]
        p2 = corners_uv[j]
        if p1 is None or p2 is None:
            continue
        ok, q1, q2 = cv2.clipLine(rect, p1, p2)
        if ok:
            cv2.line(vis, q1, q2, color, thickness)

def draw(
    image_bgr: np.ndarray,
    bboxes: List[Tuple[int,int,int,int]],
    scores: List[float],
    selected_idx: Optional[int],
    selected_bbox: Optional[Tuple[int,int,int,int]],
    selected_mask: Optional[np.ndarray],
    label: Optional[str],
    center_uv: Optional[Tuple[int,int]],
    xyz_m: Optional[Tuple[float,float,float]],
    xyz_base_m: Optional[Tuple[float,float,float]] = None,
    aabb3d: Optional[Dict[str, Any]] = None,
    obb3d: Optional[Dict[str, Any]] = None,
    obb_uv: Optional[List[Optional[Tuple[int,int]]]] = None,
    aabb_uv: Optional[List[Optional[Tuple[int,int]]]] = None,
    fps: float = 0.0,
    last_click: Optional[Tuple[int,int]] = None,
    draw_2d: bool = False,
) -> np.ndarray:
    vis = image_bgr.copy()

    if selected_mask is not None:
        vis = overlay_mask(vis, selected_mask, alpha=0.45)
    if draw_2d:
        for i, b in enumerate(bboxes):
            x1,y1,x2,y2 = b
            thick = 3 if (selected_idx is not None and i == selected_idx) else 2
            color = (0,255,0) if (selected_idx is not None and i == selected_idx) else (255,255,0)
            cv2.rectangle(vis, (x1,y1), (x2,y2), color, thick)
            sc = scores[i] if i < len(scores) else 0.0
            txt = f"[{i}] {label or 'target'} {sc:.2f}"
            cv2.putText(vis, txt, (x1, max(0, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

    # center marker
    if center_uv is not None:
        cv2.drawMarker(vis, center_uv, (0,0,255), markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)

    # click marker
    if last_click is not None:
        cv2.circle(vis, last_click, 5, (255,255,255), 2)

    # wireframe OBB (optional)
    if obb_uv is not None:
        _draw_3d_wireframe(vis, obb_uv, color=(0,0,255), thickness=2)

    # text info
    cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,0,0), 2)

    if xyz_m is not None:
        x,y,z = xyz_m
        cv2.putText(vis, f"XYZ(m)=({x:.3f},{y:.3f},{z:.3f})", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    if xyz_base_m is not None:
        xb, yb, zb = xyz_base_m
        cv2.putText(vis, f"XYZ_base(m)=({xb:.3f},{yb:.3f},{zb:.3f})", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)

    if obb3d is not None and "extent" in obb3d:
        ex, ey, ez = obb3d["extent"]
        cv2.putText(vis, f"OBB extent=({ex:.2f},{ey:.2f},{ez:.2f})m", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,0), 2)

    return vis
