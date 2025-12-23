from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import cv2
import pyrealsense2 as rs


def bbox_center(b):
    x1, y1, x2, y2 = b
    return int((x1 + x2) / 2), int((y1 + y2) / 2)


def mask_centroid(mask_bool: np.ndarray) -> Optional[Tuple[int, int]]:
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    return int(xs.mean()), int(ys.mean())


def mask_visual_center(mask_bool: np.ndarray) -> Optional[Tuple[int, int]]:
    """Visual center = point deepest inside mask (distance transform)."""
    if mask_bool is None:
        return None
    m = (mask_bool.astype(np.uint8) * 255)
    if m.max() == 0:
        return None
    dist = cv2.distanceTransform((m > 0).astype(np.uint8) * 255, cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return int(x), int(y)


def prepare_mask_for_depth(mask_bool: np.ndarray, erode_px: int = 0, keep_largest: bool = True) -> np.ndarray:
    """Clean a segmentation mask before sampling depth.

    - Erode to reduce boundary bleed (depth often wrong on edges)
    - Optionally keep largest connected component to remove speckles
    """
    if mask_bool is None:
        return mask_bool

    m = (mask_bool.astype(np.uint8) * 255)

    if keep_largest:
        num, labels = cv2.connectedComponents((m > 0).astype(np.uint8))
        if num > 1:
            # label 0 is background
            areas = [(int((labels == i).sum()), i) for i in range(1, num)]
            areas.sort(reverse=True)
            keep = areas[0][1]
            m = ((labels == keep).astype(np.uint8) * 255)

    if erode_px and erode_px > 0:
        k = int(erode_px)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        m = cv2.erode(m, kernel, iterations=1)

    return (m > 0)


def robust_depth_m(
    depth_u16: np.ndarray,
    depth_scale: float,
    u: int,
    v: int,
    mask_bool: Optional[np.ndarray] = None,
    win: int = 3,
    depth_min_m: float = 0.10,
    depth_max_m: float = 3.00,
) -> Optional[float]:
    h, w = depth_u16.shape[:2]
    u = max(0, min(u, w - 1))
    v = max(0, min(v, h - 1))

    def filter_valid(vals_u16: np.ndarray) -> np.ndarray:
        vals = vals_u16.astype(np.float32) * float(depth_scale)
        vals = vals[(vals > 0) & (vals >= depth_min_m) & (vals <= depth_max_m)]
        return vals

    # median in mask (subsample)
    if mask_bool is not None and mask_bool.shape[:2] == depth_u16.shape[:2]:
        ys, xs = np.where(mask_bool)
        if len(xs) > 80:
            idx = np.linspace(0, len(xs) - 1, num=min(1800, len(xs))).astype(int)
            vals = depth_u16[ys[idx], xs[idx]]
            vals_m = filter_valid(vals)
            if len(vals_m) > 0:
                lo, hi = np.percentile(vals_m, 5), np.percentile(vals_m, 95)
                vals_m = vals_m[(vals_m >= lo) & (vals_m <= hi)]
                if len(vals_m) > 0:
                    return float(np.median(vals_m))

    # median in small patch
    x1 = max(0, u - win); x2 = min(w, u + win + 1)
    y1 = max(0, v - win); y2 = min(h, v + win + 1)
    patch = depth_u16[y1:y2, x1:x2].reshape(-1)
    vals_m = filter_valid(patch)
    if len(vals_m) == 0:
        return None
    lo, hi = np.percentile(vals_m, 5), np.percentile(vals_m, 95)
    vals_m = vals_m[(vals_m >= lo) & (vals_m <= hi)]
    if len(vals_m) == 0:
        return None
    return float(np.median(vals_m))


def deproject_xyz(intr: rs.intrinsics, u: int, v: int, depth_m: float) -> Tuple[float, float, float]:
    X = (float(u) - float(intr.ppx)) / float(intr.fx) * float(depth_m)
    Y = (float(v) - float(intr.ppy)) / float(intr.fy) * float(depth_m)
    Z = float(depth_m)
    return float(X), float(Y), float(Z)


def _sample_points_from_mask(
    intr: rs.intrinsics,
    depth_u16: np.ndarray,
    depth_scale: float,
    mask_bool: np.ndarray,
    depth_min_m: float,
    depth_max_m: float,
    max_points: int,
    erode_px: int = 0,
) -> Optional[np.ndarray]:
    mask_bool = prepare_mask_for_depth(mask_bool, erode_px=erode_px, keep_largest=True)
    ys, xs = np.where(mask_bool)
    if len(xs) < 40:
        return None

    # deterministic subsample
    n = len(xs)
    take = min(max_points, n)
    idx = np.linspace(0, n - 1, num=take).astype(int)
    xs = xs[idx].astype(np.float32)
    ys = ys[idx].astype(np.float32)

    d_u16 = depth_u16[ys.astype(int), xs.astype(int)].astype(np.float32)
    z = d_u16 * float(depth_scale)

    valid = (z > 0) & (z >= depth_min_m) & (z <= depth_max_m)
    if valid.sum() < 30:
        return None

    xs = xs[valid]; ys = ys[valid]; z = z[valid]

    # remove depth outliers (stabilize PCA)
    lo, hi = np.percentile(z, 5), np.percentile(z, 95)
    keep = (z >= lo) & (z <= hi)
    xs = xs[keep]; ys = ys[keep]; z = z[keep]
    if z.shape[0] < 30:
        return None

    X = (xs - float(intr.ppx)) / float(intr.fx) * z
    Y = (ys - float(intr.ppy)) / float(intr.fy) * z
    Z = z

    pts = np.stack([X, Y, Z], axis=1).astype(np.float32)
    return pts


def aabb3d_from_mask(
    intr: rs.intrinsics,
    depth_u16: np.ndarray,
    depth_scale: float,
    mask_bool: np.ndarray,
    depth_min_m: float,
    depth_max_m: float,
    max_points: int = 2000,
    erode_px: int = 0,
) -> Optional[Dict[str, Any]]:
    pts = _sample_points_from_mask(
        intr, depth_u16, depth_scale, mask_bool, depth_min_m, depth_max_m, max_points, erode_px=erode_px
    )
    if pts is None:
        return None
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return {
        "min": [float(mn[0]), float(mn[1]), float(mn[2])],
        "max": [float(mx[0]), float(mx[1]), float(mx[2])],
        "points": int(len(pts))
    }


def obb3d_from_mask(
    intr: rs.intrinsics,
    depth_u16: np.ndarray,
    depth_scale: float,
    mask_bool: np.ndarray,
    depth_min_m: float,
    depth_max_m: float,
    max_points: int = 2000,
    erode_px: int = 0,
) -> Optional[Dict[str, Any]]:
    pts = _sample_points_from_mask(
        intr, depth_u16, depth_scale, mask_bool, depth_min_m, depth_max_m, max_points, erode_px=erode_px
    )
    if pts is None:
        return None

    c = pts.mean(axis=0)
    X = pts - c

    # PCA SVD
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    R = Vt.T
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0

    proj = X @ R
    mn = proj.min(axis=0)
    mx = proj.max(axis=0)
    extent = mx - mn

    center_local = (mn + mx) / 2.0
    center_world = c + (R @ center_local)

    return {
        "center": [float(center_world[0]), float(center_world[1]), float(center_world[2])],
        "R": [[float(R[0, 0]), float(R[0, 1]), float(R[0, 2])],
              [float(R[1, 0]), float(R[1, 1]), float(R[1, 2])],
              [float(R[2, 0]), float(R[2, 1]), float(R[2, 2])]],
        "extent": [float(extent[0]), float(extent[1]), float(extent[2])],
        "points": int(len(pts))
    }


# ----------- 3D box draw helpers (project corners) -----------

def project_point(intr: rs.intrinsics, X: float, Y: float, Z: float) -> Optional[Tuple[int, int]]:
    if Z <= 1e-6:
        return None
    u = int(round(float(intr.fx) * (X / Z) + float(intr.ppx)))
    v = int(round(float(intr.fy) * (Y / Z) + float(intr.ppy)))
    return (u, v)


def project_points(intr: rs.intrinsics, pts_xyz: np.ndarray) -> List[Optional[Tuple[int, int]]]:
    return [project_point(intr, float(p[0]), float(p[1]), float(p[2])) for p in pts_xyz]


def aabb3d_corners(aabb3d: dict) -> np.ndarray:
    mn = np.array(aabb3d["min"], dtype=np.float32)
    mx = np.array(aabb3d["max"], dtype=np.float32)
    return np.array([
        [mn[0], mn[1], mn[2]],
        [mx[0], mn[1], mn[2]],
        [mn[0], mx[1], mn[2]],
        [mx[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]],
        [mx[0], mn[1], mx[2]],
        [mn[0], mx[1], mx[2]],
        [mx[0], mx[1], mx[2]],
    ], dtype=np.float32)


def obb3d_corners(obb3d: dict) -> np.ndarray:
    c = np.array(obb3d["center"], dtype=np.float32)
    R = np.array(obb3d["R"], dtype=np.float32)
    ext = np.array(obb3d["extent"], dtype=np.float32)
    half = ext / 2.0

    signs = np.array([
        [-1, -1, -1], [ 1, -1, -1], [-1,  1, -1], [ 1,  1, -1],
        [-1, -1,  1], [ 1, -1,  1], [-1,  1,  1], [ 1,  1,  1],
    ], dtype=np.float32)

    local = signs * half[None, :]
    corners = c[None, :] + local @ R.T
    return corners

def robust_depth_in_bbox(
    depth_u16: np.ndarray,
    depth_scale: float,
    bbox_xyxy: Tuple[int,int,int,int],
    stride: int = 4,
    depth_min_m: float = 0.15,
    depth_max_m: float = 3.0,
) -> Optional[float]:
    x1,y1,x2,y2 = bbox_xyxy
    h, w = depth_u16.shape[:2]
    x1 = max(0, min(w-1, int(x1))); x2 = max(0, min(w-1, int(x2)))
    y1 = max(0, min(h-1, int(y1))); y2 = max(0, min(h-1, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None

    patch = depth_u16[y1:y2:stride, x1:x2:stride].astype(np.float32) * float(depth_scale)
    vals = patch[(patch > 0) & (patch >= depth_min_m) & (patch <= depth_max_m)]
    if vals.size < 25:
        return None

    lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
    vals = vals[(vals >= lo) & (vals <= hi)]
    if vals.size == 0:
        return None
    return float(np.median(vals))