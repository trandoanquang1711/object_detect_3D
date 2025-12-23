import argparse
import threading
import queue
import time

import numpy as np
import cv2

import pyrealsense2 as rs
from ultralytics import YOLO

# ---- MobileSAM (SAM-like API) ----
# Expected to provide:
#   from mobile_sam import sam_model_registry, SamPredictor
# If your install differs, adjust imports accordingly.
try:
    from MobileSAM.mobile_sam import sam_model_registry, SamPredictor
except Exception as e:
    sam_model_registry = None
    SamPredictor = None
    _mobilesam_import_err = e


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a binary mask onto BGR image."""
    out = image_bgr.copy()
    if mask.dtype != np.uint8:
        mask_u8 = (mask.astype(np.bool_) * 255).astype(np.uint8)
    else:
        mask_u8 = mask
    colored = np.zeros_like(out)
    colored[:, :, 1] = mask_u8  # green channel
    out = cv2.addWeighted(out, 1.0, colored, alpha, 0)
    return out


def input_thread_fn(prompt_q: "queue.Queue[str]"):
    """
    Blocking terminal input loop.
    Type:
      - 'apple' (or any object) to trigger detect+mask
      - 'clear' to clear overlay
      - 'quit' to exit
    """
    while True:
        try:
            s = input("\nEnter target | 'clear' | 'hold' | 'track' | 'quit': ").strip()

        except EOFError:
            s = "quit"
        prompt_q.put(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default="yolov8s-worldv2.pt", help="YOLO-World weights (try n/s versions)")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference size (reduce to 512/416 if slow/OOM)")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--iou", type=float, default=0.50, help="YOLO IoU threshold")
    ap.add_argument("--max_det", type=int, default=10, help="Max detections")
    ap.add_argument("--mobilesam_type", default="vit_t", help="MobileSAM model type key, often 'vit_t'")
    ap.add_argument("--mobilesam_ckpt", required=True, help="Path to MobileSAM checkpoint .pth/.pt")
    args = ap.parse_args()

    if SamPredictor is None or sam_model_registry is None:
        print("ERROR: Could not import MobileSAM.")
        print("Import error:", repr(_mobilesam_import_err))
        print("\nFix: install MobileSAM package (module name 'mobile_sam') and retry.")
        return

    # -------------------------
    # 1) Start RealSense
    # -------------------------
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()  # meters per unit

    # -------------------------
    # 2) Load YOLO-World
    # -------------------------
    yolo = YOLO(args.yolo)

    # -------------------------
    # 3) Load MobileSAM
    # -------------------------
    sam = sam_model_registry[args.mobilesam_type](checkpoint=args.mobilesam_ckpt)
    predictor = SamPredictor(sam)

    # -------------------------
    # 4) Input thread
    # -------------------------
    prompt_q: "queue.Queue[str]" = queue.Queue()
    t = threading.Thread(target=input_thread_fn, args=(prompt_q,), daemon=True)
    t.start()

    # State for visualization
    last_prompt = None
    last_bbox_xyxy = None  # (x1,y1,x2,y2)
    last_mask = None       # HxW bool
    last_label = None
    last_score = None
    should_quit = False
    frame_idx = 0
    track_mode = True  # True = bám theo vật, False = giữ cố định overlay
    YOLO_EVERY = 1  # 4GB VRAM: 3~5 là ổn
    SAM_EVERY = 2 # 6~12 tùy máy, càng lớn càng nhẹ
    miss_count = 0
    MISS_MAX = 15  # nếu mất mục tiêu lâu thì tự xóa bbox/mask

    # FPS
    fps_t = time.time()
    fps = 0.0

    print("Running... camera stream is live.")
    print("When you type a target in terminal, it will detect bbox + mask ONCE, then keep showing overlay.\n")

    try:
        while not should_quit:
            # Check terminal commands
            while not prompt_q.empty():
                cmd = prompt_q.get_nowait()
                if cmd.lower() in ["quit", "q", "exit"]:
                    should_quit = True
                    break
                if cmd.lower() == "clear":
                    last_prompt = None
                    last_bbox_xyxy = None
                    last_mask = None
                    last_label = None
                    last_score = None
                    print("[INFO] Cleared overlay.")
                    continue
                if len(cmd) > 0:
                    last_prompt = cmd
                    print(f"[INFO] Target set: '{last_prompt}'. Will run detect+mask on next frame...")

                    # Trigger “one-shot” detect on next acquired frame
                    # (we do it immediately after grabbing current frame below)
                    # We'll set a flag:
                    trigger_now = True
                else:
                    trigger_now = False

            # Grab frames
            frames = pipeline.wait_for_frames()
            frames = align.process(frames)
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color = np.asanyarray(color_frame.get_data())  # BGR
            depth = np.asanyarray(depth_frame.get_data())  # uint16

            # Default visualization
            vis = color.copy()

            # If user just entered a new prompt, run YOLO + MobileSAM once
            # We detect trigger by looking for printed message + last_prompt updated.
            # More robust: run when last_prompt changed compared to last detection prompt.
            if last_prompt is not None:
                # If prompt changed since last detection, run detection/mask once
                # We'll store a "detected_for_prompt" marker
                if getattr(main, "_detected_for_prompt", None) != last_prompt:
                    # 1) YOLO-World: set classes to prompt (single)
                    yolo.set_classes([last_prompt])

                    results = yolo.predict(
                        source=color,
                        imgsz=args.imgsz,
                        conf=args.conf,
                        iou=args.iou,
                        max_det=args.max_det,
                        verbose=False
                    )
                    r = results[0]
                    boxes = r.boxes

                    if boxes is None or len(boxes) == 0:
                        print(f"[WARN] No detection for '{last_prompt}'. Try another word or lower --conf.")
                        last_bbox_xyxy = None
                        last_mask = None
                        last_label = last_prompt
                        last_score = None
                        setattr(main, "_detected_for_prompt", last_prompt)
                    else:
                        # pick best score
                        confs = boxes.conf.cpu().numpy()
                        best_i = int(np.argmax(confs))
                        xyxy = boxes.xyxy.cpu().numpy()[best_i]
                        sc = float(confs[best_i])

                        x1, y1, x2, y2 = [int(v) for v in xyxy]
                        x1 = max(0, min(x1, color.shape[1] - 1))
                        x2 = max(0, min(x2, color.shape[1] - 1))
                        y1 = max(0, min(y1, color.shape[0] - 1))
                        y2 = max(0, min(y2, color.shape[0] - 1))

                        # 2) MobileSAM: bbox -> mask
                        # MobileSAM expects RGB for set_image
                        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
                        predictor.set_image(rgb)

                        box = np.array([x1, y1, x2, y2], dtype=np.float32)
                        masks, scores, logits = predictor.predict(
                            box=box[None, :],
                            multimask_output=False
                        )
                        mask = masks[0].astype(bool)

                        last_bbox_xyxy = (x1, y1, x2, y2)
                        last_mask = mask
                        last_label = last_prompt
                        last_score = sc

                        # Print JSON-like result
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        d_raw = int(depth[cy, cx])
                        d_m = float(d_raw) * float(depth_scale)

                        print({
                            "label": last_label,
                            "score": round(last_score, 4),
                            "bbox_xyxy": [x1, y1, x2, y2],
                            "center_px": [cx, cy],
                            "depth_m_center": round(d_m, 4)
                        })

                        setattr(main, "_detected_for_prompt", last_prompt)

            # Draw last results (persist on screen)
            if last_bbox_xyxy is not None:
                x1, y1, x2, y2 = last_bbox_xyxy
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                cv2.circle(vis, (cx, cy), 4, (0, 0, 255), -1)

                d_raw = int(depth[cy, cx])
                d_m = float(d_raw) * float(depth_scale)

                txt = f"{last_label} {'' if last_score is None else f'{last_score:.2f}'} depth={d_m:.2f}m"
                cv2.putText(vis, txt, (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            if last_mask is not None:
                vis = overlay_mask(vis, last_mask, alpha=0.45)

            # FPS
            now = time.time()
            dt = now - fps_t
            fps_t = now
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if dt > 0 else fps
            cv2.putText(vis, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

            cv2.imshow("D435i + YOLO-World (on-demand) + MobileSAM mask", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in [27, ord('q')]:
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
