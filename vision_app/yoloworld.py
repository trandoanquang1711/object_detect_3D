from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
import inspect
import torch
from ultralytics import YOLO


@dataclass
class DetResult:
    bbox_xyxy: Tuple[int, int, int, int]
    score: float
    label: str


def iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


class YoloWorldDetector:
    def __init__(self, weights: str):
        self.model = YOLO(weights)
        self.current_prompt: Optional[str] = None
        if not hasattr(self.model, "set_classes"):
            raise RuntimeError("Ultralytics YOLO has no set_classes(). Update: pip install -U ultralytics")

    @staticmethod
    def _normalize_prompt(p: str) -> str:
        return " ".join(p.strip().split())

    def set_prompt(self, prompt: str):
        prompt = self._normalize_prompt(prompt)
        if not prompt:
            return
        if self.current_prompt == prompt:
            return

        nn_model = getattr(self.model, "model", None)
        try:
            if nn_model is not None and hasattr(nn_model, "set_classes"):
                sig = inspect.signature(nn_model.set_classes)
                if "cache_clip_model" in sig.parameters:
                    nn_model.set_classes([prompt], cache_clip_model=False)
                else:
                    nn_model.set_classes([prompt])
            else:
                self.model.set_classes([prompt])

        except RuntimeError as e:
            msg = str(e)
            if "Expected all tensors to be on the same device" in msg and nn_model is not None:
                dev = "cuda:0" if torch.cuda.is_available() else "cpu"
                nn_model.to("cpu")
                nn_model.set_classes([prompt])
                nn_model.to(dev)
            else:
                raise

        self.current_prompt = prompt

    def detect_many(
        self,
        image_bgr: np.ndarray,
        imgsz: int,
        conf: float,
        iou: float,
        max_det: int,
        topk: int = 10,
    ) -> List[DetResult]:
        if not self.current_prompt:
            return []

        results = self.model.predict(
            source=image_bgr,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
        )
        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        order = np.argsort(-confs)[: max(1, int(topk))]
        h, w = image_bgr.shape[:2]

        out: List[DetResult] = []
        for i in order:
            x1, y1, x2, y2 = [int(v) for v in xyxy[i]]
            x1 = max(0, min(x1, w - 1))
            x2 = max(0, min(x2, w - 1))
            y1 = max(0, min(y1, h - 1))
            y2 = max(0, min(y2, h - 1))
            cand = DetResult((x1, y1, x2, y2), float(confs[i]), self.current_prompt)

            # mini-NMS: giảm bbox trùng/ráng do prompt mơ hồ
            keep = True
            for k in out:
                if iou_xyxy(cand.bbox_xyxy, k.bbox_xyxy) >= 0.70:
                    keep = False
                    break
            if keep:
                out.append(cand)

            if len(out) >= max(1, int(topk)):
                break

        return out
