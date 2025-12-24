import json
import time
import queue
from typing import Optional, Tuple, List

import cv2
import numpy as np

# Robust imports for both:
#   - python -m vision_app.main
#   - python vision_app/main.py
if __package__:
    from .config import parse_args
    from .state import AppState
    from .commands import PromptListener, Command, CmdType
    from .realsense import RealSenseD435i
    from .yoloworld import YoloWorldDetector, iou_xyxy
    from .mobilesam import MobileSamSegmenter
    from .ui import ClickQueue
    from .overlay import draw
    from .box3d_filter import Box3DFilter
    from .corner_filter import Corner2DFilter
    from .geometry import (
        bbox_center,
        mask_centroid,
        mask_visual_center,
        robust_depth_m,
        deproject_xyz,
        prepare_mask_for_depth,
        aabb3d_from_mask,
        obb3d_from_mask,
        aabb3d_corners,
        obb3d_corners,
        project_points,
        robust_depth_in_bbox,
    )
    from .pseudo3d import Pseudo3DBoxDrawer
    from .tracker_iou import IoUTracker
    from .transforms import load_T_json, transform_point, rot_from_T
else:  # running as script
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.abspath(__file__)))

    from config import parse_args
    from state import AppState
    from commands import PromptListener, Command, CmdType
    from realsense import RealSenseD435i
    from yoloworld import YoloWorldDetector, iou_xyxy
    from mobilesam import MobileSamSegmenter
    from ui import ClickQueue
    from overlay import draw
    from box3d_filter import Box3DFilter
    from corner_filter import Corner2DFilter
    from geometry import (
        bbox_center,
        mask_centroid,
        mask_visual_center,
        robust_depth_m,
        deproject_xyz,
        prepare_mask_for_depth,
        aabb3d_from_mask,
        obb3d_from_mask,
        aabb3d_corners,
        obb3d_corners,
        project_points,
        robust_depth_in_bbox,
    )
    from pseudo3d import Pseudo3DBoxDrawer
    from tracker_iou import IoUTracker
    from transforms import load_T_json, transform_point, rot_from_T


def _contains(b, x, y) -> bool:
    x1, y1, x2, y2 = b
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def _choose_track_by_point(
    bboxes: List[Tuple[int, int, int, int]],
    tids: List[int],
    px: int,
    py: int,
) -> Optional[int]:
    for b, tid in zip(bboxes, tids):
        if _contains(b, px, py):
            return int(tid)
    if not bboxes:
        return None
    # fallback: closest center
    best_tid = int(tids[0])
    best_d2 = 1e18
    for b, tid in zip(bboxes, tids):
        cx, cy = bbox_center(b)
        d2 = (cx - px) ** 2 + (cy - py) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_tid = int(tid)
    return best_tid


def _choose_track_keep(
    prev_tid: Optional[int],
    prev_bbox: Optional[Tuple[int, int, int, int]],
    bboxes: List[Tuple[int, int, int, int]],
    tids: List[int],
    keep_iou_min: float,
    keep_dist_px: int,
) -> Optional[int]:
    if prev_tid is not None and prev_tid in tids:
        return int(prev_tid)
    if prev_bbox is None or not bboxes:
        return None

    try:
        from tracker_iou import iou_xyxy as _iou
    except Exception:
        try:
            from .tracker_iou import iou_xyxy as _iou
        except Exception:
            _iou = None

    if _iou is None:
        return None

    best_iou = -1.0
    best_tid = None
    for b, tid in zip(bboxes, tids):
        v = float(_iou(prev_bbox, b))
        if v > best_iou:
            best_iou = v
            best_tid = int(tid)
    if best_tid is not None and best_iou >= float(keep_iou_min):
        return best_tid

    if keep_dist_px and keep_dist_px > 0:
        cx0, cy0 = bbox_center(prev_bbox)
        best_d = 1e9
        best_tid2 = None
        for b, tid in zip(bboxes, tids):
            cx, cy = bbox_center(b)
            d = ((cx - cx0) ** 2 + (cy - cy0) ** 2) ** 0.5
            if d < best_d:
                best_d = d
                best_tid2 = int(tid)
        if best_tid2 is not None and best_d <= float(keep_dist_px):
            return best_tid2

    return None


def _clear_selected_3d(state: AppState, box_filter: Box3DFilter, corner_filter: Corner2DFilter):
    state.selected_mask = None
    state.mask_bbox = None
    state.aabb3d_m = None
    state.obb3d_m = None
    box_filter.reset()
    corner_filter.reset()


def main():
    cfg = parse_args()
    state = AppState()

    # optional extrinsics: base <- camera
    T_base_cam = None
    R_base_cam = None
    if cfg.extrinsics_json:
        try:
            T_base_cam = load_T_json(cfg.extrinsics_json)
            R_base_cam = rot_from_T(T_base_cam)
            print(f"[INFO] Loaded extrinsics base<-cam: {cfg.extrinsics_json}")
        except Exception as e:
            print(f"[WARN] Failed to load extrinsics '{cfg.extrinsics_json}': {e}")

    cmd_q: "queue.Queue[Command]" = queue.Queue()
    PromptListener(cmd_q).start()

    cam = RealSenseD435i()
    cam.start()

    detector = YoloWorldDetector(cfg.yolo_weights)
    segmenter = MobileSamSegmenter(cfg.sam_type, cfg.sam_ckpt)

    # 3D smoothing
    box_filter = Box3DFilter(alpha=cfg.box3d_alpha, rot_alpha=cfg.box3d_rot_alpha)
    corner_filter = Corner2DFilter(alpha=cfg.corner2d_alpha)

    # tracking + pseudo-3D
    tracker = IoUTracker(iou_thr=cfg.track_iou_thr, max_age=cfg.track_max_age, smooth_alpha=cfg.bbox_smooth_alpha)
    p3d = Pseudo3DBoxDrawer(depth_is_far=True, alpha_ema=cfg.p3d_alpha_ema, face_alpha=cfg.p3d_face_alpha)

    win = "D435i + YOLO-World + MobileSAM (3D stable)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    clicks = ClickQueue()
    cv2.setMouseCallback(win, clicks.callback)

    fps_t = time.time()
    fps = 0.0

    last_print_frame = -999
    print_on_next = False

    print("\n[INFO] Type target (e.g. 'bottle', 'phone', 'keyboard').")
    print("[INFO] Left-click chooses instance + refines mask. Right-click clears overlay.")
    print("[INFO] Commands: hold | track | clear | yolo_every N | sam_every N | quit\n")

    try:
        while not state.quit:
            # ---------- commands ----------
            while not cmd_q.empty():
                cmd = cmd_q.get_nowait()

                if cmd.type == CmdType.QUIT:
                    state.quit = True
                    break

                if cmd.type == CmdType.CLEAR:
                    state.clear_overlay()
                    tracker.reset()
                    box_filter.reset()
                    corner_filter.reset()
                    p3d.reset()
                    print("[INFO] cleared overlay")
                    continue

                if cmd.type == CmdType.HOLD:
                    state.mode_track = False
                    print("[INFO] HOLD mode")
                    continue

                if cmd.type == CmdType.TRACK:
                    state.mode_track = True
                    print("[INFO] TRACK mode")
                    continue

                if cmd.type == CmdType.SET_YOLO_EVERY:
                    cfg.yolo_every = max(1, int(cmd.value))
                    print(f"[INFO] yolo_every={cfg.yolo_every}")
                    continue

                if cmd.type == CmdType.SET_SAM_EVERY:
                    cfg.sam_every = max(1, int(cmd.value))
                    print(f"[INFO] sam_every={cfg.sam_every}")
                    continue

                if cmd.type == CmdType.SET_TARGET:
                    new_t = str(cmd.value).strip()
                    if not new_t:
                        continue
                    state.clear_overlay()
                    tracker.reset()
                    box_filter.reset()
                    corner_filter.reset()
                    p3d.reset()

                    state.target = new_t
                    state.mode_track = True
                    state.force_update = True
                    state.miss_count = 0
                    try:
                        detector.set_prompt(state.target)
                        print(f"[INFO] target='{state.target}' (TRACK, reset overlay)")
                        print_on_next = True
                    except Exception as e:
                        print(f"[ERR] set_prompt failed: {e}")
                        state.target = None
                    continue

            # ---------- read camera ----------
            fb = cam.read()
            color = fb.color_bgr
            depth = fb.depth_u16
            intr = fb.intr
            depth_scale = fb.depth_scale

            state.frame_idx += 1
            corner_filter.step_age()
            if hasattr(p3d, "step_age"):
                p3d.step_age()

            # ---------- mouse clicks ----------
            for ev in clicks.pop_all():
                if ev.button == "right":
                    state.clear_overlay()
                    tracker.reset()
                    box_filter.reset()
                    corner_filter.reset()
                    p3d.reset()
                    print("[INFO] right-click: cleared overlay")
                    continue

                if ev.button == "left":
                    state.last_click = (ev.x, ev.y)
                    if state.target is None:
                        print("[WARN] click ignored: no target")
                        continue
                    state.force_update = True
                    state.refine_point = (ev.x, ev.y)
                    state.refine_pending = True
                    print_on_next = True

            # ---------- update YOLO ----------
            if state.target and state.mode_track:
                do_yolo = state.force_update or (state.frame_idx % cfg.yolo_every == 0)

                if do_yolo:
                    dets = detector.detect_many(
                        color,
                        imgsz=cfg.imgsz,
                        conf=cfg.conf,
                        iou=cfg.iou,
                        max_det=cfg.max_det,
                        topk=cfg.topk,
                    )

                    if len(dets) == 0:
                        state.miss_count += 1
                        if state.miss_count >= cfg.miss_max:
                            print(f"[WARN] lost '{state.target}' -> clearing")
                            state.clear_overlay()
                            tracker.reset()
                            box_filter.reset()
                            corner_filter.reset()
                            p3d.reset()
                            state.miss_count = 0
                    else:
                        state.miss_count = 0
                        dets_pairs = [(tuple(d.bbox_xyxy), float(d.score)) for d in dets]
                        tracks = tracker.update(dets_pairs)
                        tracks_all = tracks

                        # tracks_draw: confirmed only; if none confirmed yet -> show fresh only when no selection
                        confirm_hits = max(1, getattr(tracker, "min_hits", 2))
                        tracks_draw = [t for t in tracks_all if (t.age == 0 and t.hits >= confirm_hits)]
                        if not tracks_draw:
                            if state.selected_tid is None:
                                tracks_draw = [t for t in tracks_all if t.age == 0]
                            else:
                                tracks_draw = []
                        tracks_draw = sorted(tracks_draw, key=lambda t: t.score, reverse=True)[:3]

                        state.det_bboxes = [t.bbox for t in tracks_draw]
                        state.det_scores = [t.score for t in tracks_draw]
                        state.det_ids = [t.tid for t in tracks_draw]

                        # Choose / keep selected_tid
                        prev_sel_tid = state.selected_tid
                        if state.refine_pending and state.refine_point is not None:
                            px, py = state.refine_point
                            sel_tid = _choose_track_by_point(state.det_bboxes, state.det_ids, px, py)
                            state.selected_tid = sel_tid
                        else:
                            keep_tid = _choose_track_keep(
                                prev_tid=state.selected_tid,
                                prev_bbox=state.selected_bbox,
                                bboxes=state.det_bboxes,
                                tids=state.det_ids,
                                keep_iou_min=cfg.keep_iou_min,
                                keep_dist_px=cfg.keep_dist_px,
                            )
                            if keep_tid is not None:
                                state.selected_tid = keep_tid

                        if state.selected_tid is None and state.det_ids:
                            best_i = int(np.argmax(np.array(state.det_scores, dtype=np.float32)))
                            state.selected_tid = int(state.det_ids[best_i])

                        # If selection changed -> reset mask/3D
                        if state.selected_tid != prev_sel_tid:
                            state.selected_mask = None
                            state.mask_bbox = None
                            state.aabb3d_m = None
                            state.obb3d_m = None
                            box_filter.reset()
                            corner_filter.reset()

                        # Update selected bbox/score
                        if state.selected_tid is not None and state.selected_tid in state.det_ids:
                            si = state.det_ids.index(state.selected_tid)
                            state.selected_idx = si
                            state.selected_bbox = state.det_bboxes[si]
                            state.selected_score = state.det_scores[si]
                        else:
                            state.selected_idx = None
                            state.selected_bbox = None
                            state.selected_score = None

                            # FIX: mất bbox thì xoá luôn mask + 3D để khỏi "treo"
                            _clear_selected_3d(state, box_filter, corner_filter)

            # ---------- update SAM (only when needed) ----------
            mask_updated = False
            if state.target and state.mode_track and state.selected_bbox is not None:
                do_sam = state.force_update or (state.frame_idx % cfg.sam_every == 0) or state.refine_pending

                # If bbox moved a lot since last mask -> force SAM refresh
                if (not do_sam) and (state.mask_bbox is not None):
                    try:
                        mv_iou = float(iou_xyxy(state.selected_bbox, state.mask_bbox))
                    except Exception:
                        mv_iou = 1.0
                    if mv_iou < 0.60:
                        do_sam = True

                if do_sam:
                    if state.refine_pending and state.refine_point is not None:
                        mask = segmenter.segment_from_box_and_point(color, state.selected_bbox, state.refine_point)
                    else:
                        mask = segmenter.segment_from_box(color, state.selected_bbox)

                    if cfg.min_mask_area > 0 and int(mask.sum()) < cfg.min_mask_area:
                        state.selected_mask = None
                        state.mask_bbox = None
                    else:
                        state.selected_mask = mask
                        state.mask_bbox = state.selected_bbox

                    state.refine_pending = False
                    mask_updated = True
                    state.force_update = False

            # ---------- compute center + depth (every frame) ----------
            state.center_uv = None
            state.depth_m = None
            state.xyz_m = None
            state.xyz_base_m = None

            if state.selected_bbox is not None:
                u, v = bbox_center(state.selected_bbox)
                if state.selected_mask is not None:
                    vc = mask_visual_center(state.selected_mask)
                    if vc is not None:
                        u, v = vc
                    else:
                        cc = mask_centroid(state.selected_mask)
                        if cc is not None:
                            u, v = cc
                state.center_uv = (int(u), int(v))

                d = robust_depth_m(
                    depth,
                    depth_scale,
                    int(u),
                    int(v),
                    mask_bool=state.selected_mask,
                    win=cfg.depth_win,
                    depth_min_m=cfg.depth_min_m,
                    depth_max_m=cfg.depth_max_m,
                )
                state.depth_m = d
                if d is not None:
                    state.xyz_m = deproject_xyz(intr, int(u), int(v), float(d))
                    if T_base_cam is not None:
                        state.xyz_base_m = transform_point(T_base_cam, state.xyz_m)

            # ---------- 3D update (throttled + gated) ----------
            obb_uv = None
            aabb_uv = None

            do_3d = mask_updated or (state.frame_idx % cfg.box3d_every == 0)
            if do_3d and state.selected_mask is not None:
                mask3d = prepare_mask_for_depth(
                    state.selected_mask,
                    erode_px=cfg.mask_erode_px,
                    keep_largest=cfg.mask_keep_largest,
                )

                raw_aabb = aabb3d_from_mask(
                    intr=intr,
                    depth_u16=depth,
                    depth_scale=depth_scale,
                    mask_bool=mask3d,
                    depth_min_m=cfg.depth_min_m,
                    depth_max_m=cfg.depth_max_m,
                    max_points=cfg.aabb_max_points,
                )
                raw_obb = obb3d_from_mask(
                    intr=intr,
                    depth_u16=depth,
                    depth_scale=depth_scale,
                    mask_bool=mask3d,
                    depth_min_m=cfg.depth_min_m,
                    depth_max_m=cfg.depth_max_m,
                    max_points=cfg.aabb_max_points,
                )

                if raw_aabb is not None:
                    state.aabb3d_m = raw_aabb

                if raw_obb is not None:
                    pts_n = int(raw_obb.get("points", 0))
                    ext = raw_obb.get("extent", [0, 0, 0])
                    cz = float(raw_obb.get("center", [0, 0, 0])[2])
                    ext_ok = all(cfg.extent_min_m <= float(e) <= cfg.extent_max_m for e in ext)

                    if (
                        pts_n >= cfg.obb_min_points
                        and ext_ok
                        and (cfg.depth_min_m <= cz <= cfg.depth_max_m)
                    ):
                        # temporal gating vs previous OBB to reduce "jump/rác"
                        if state.obb3d_m is not None:
                            try:
                                c_prev = np.array(state.obb3d_m.get("center", [0, 0, 0]), dtype=np.float32)
                                c_new = np.array(raw_obb.get("center", [0, 0, 0]), dtype=np.float32)
                                if float(np.linalg.norm(c_new - c_prev)) > 0.25:
                                    raw_obb = None
                            except Exception:
                                pass

                        if raw_obb is not None and state.obb3d_m is not None:
                            try:
                                e_prev = np.array(state.obb3d_m.get("extent", [1e-6, 1e-6, 1e-6]), dtype=np.float32) + 1e-6
                                e_new = np.array(raw_obb.get("extent", [0, 0, 0]), dtype=np.float32)
                                ratio = e_new / e_prev
                                if np.any(ratio < 0.50) or np.any(ratio > 2.00):
                                    raw_obb = None
                            except Exception:
                                pass

                        if raw_obb is not None:
                            state.obb3d_m = box_filter.update(raw_obb)
                    # else: keep old OBB

            # ---------- project 3D corners every frame ----------
            if state.obb3d_m is not None:
                corners3d = obb3d_corners(state.obb3d_m)
                obb_uv_raw = project_points(intr, corners3d)
                obb_uv = corner_filter.update(getattr(state, "selected_tid", None), obb_uv_raw)

            if state.aabb3d_m is not None:
                corners3d = aabb3d_corners(state.aabb3d_m)
                aabb_uv = project_points(intr, corners3d)

            # ---------- printing ----------
            should_print = False
            if cfg.print_every > 0 and (state.frame_idx - last_print_frame) >= cfg.print_every:
                should_print = True
            if print_on_next:
                should_print = True

            if should_print and state.target and state.selected_bbox is not None:
                payload = {
                    "label": state.target,
                    "tid": int(state.selected_tid) if state.selected_tid is not None else None,
                    "score": round(float(state.selected_score or 0.0), 4),
                    "bbox_xyxy": list(map(int, state.selected_bbox)),
                    "center_uv": list(state.center_uv) if state.center_uv else None,
                    "depth_m": round(float(state.depth_m), 4) if state.depth_m else None,
                    "xyz_cam_m": [round(float(x), 4) for x in state.xyz_m] if state.xyz_m else None,
                    "xyz_base_m": [round(float(x), 4) for x in state.xyz_base_m] if state.xyz_base_m else None,
                    "obb3d_cam": state.obb3d_m,
                }
                print(json.dumps(payload, ensure_ascii=False))
                last_print_frame = state.frame_idx
                print_on_next = False

            # ---------- fps + draw ----------
            now = time.time()
            dt = now - fps_t
            fps_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if dt > 0 else fps

            # nếu mất bbox thì clear luôn 3D để khỏi wireframe treo
            if state.selected_bbox is None and (state.selected_mask is not None or state.obb3d_m is not None):
                _clear_selected_3d(state, box_filter, corner_filter)

            vis = draw(
                image_bgr=color,
                bboxes=state.det_bboxes,
                scores=state.det_scores,
                selected_idx=state.selected_idx,
                selected_bbox=state.selected_bbox,
                selected_mask=state.selected_mask,
                label=state.target,
                center_uv=state.center_uv,
                xyz_m=state.xyz_m,
                xyz_base_m=state.xyz_base_m,
                aabb3d=state.aabb3d_m,
                obb3d=state.obb3d_m,
                obb_uv=obb_uv,
                aabb_uv=aabb_uv,
                fps=fps,
                last_click=state.last_click,
                draw_2d=cfg.draw_2d,
            )

            # ---------- pseudo-3D for ALL detections ----------
            if state.target and state.det_ids:
                for bbox, sc, tid in zip(state.det_bboxes, state.det_scores, state.det_ids):
                    d = robust_depth_in_bbox(
                        depth_u16=depth,
                        depth_scale=depth_scale,
                        bbox_xyxy=bbox,
                        stride=cfg.p3d_depth_stride,
                        depth_min_m=cfg.depth_min_m,
                        depth_max_m=cfg.depth_max_m,
                    )
                    if d is None:
                        dn = None
                    else:
                        dn = (float(d) - float(cfg.depth_min_m)) / max(1e-6, float(cfg.depth_max_m - cfg.depth_min_m))
                        dn = max(0.0, min(1.0, dn))

                    is_sel = (state.selected_tid is not None and int(tid) == int(state.selected_tid))
                    color_box = (0, 0, 255) if is_sel else (0, 255, 0)

                    p3d.draw(
                        vis,
                        bbox_xyxy=bbox,
                        depth_norm=dn,
                        label=state.target,
                        score=float(sc),
                        object_id=int(tid),
                        color=color_box,
                        thickness=3 if is_sel else 2,
                        draw_ground=False,
                    )

            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break

    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
