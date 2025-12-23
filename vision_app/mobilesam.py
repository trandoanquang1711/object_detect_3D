from typing import Tuple, Optional
import numpy as np
import cv2
import torch

try:
    from MobileSAM.mobile_sam import sam_model_registry, SamPredictor
except Exception as e:
    sam_model_registry = None
    SamPredictor = None
    _IMPORT_ERR = e

class MobileSamSegmenter:
    def __init__(self, sam_type: str, ckpt_path: str, device: Optional[str] = None):
        if sam_model_registry is None or SamPredictor is None:
            raise RuntimeError(f"Cannot import MobileSAM: {repr(_IMPORT_ERR)}")

        if sam_type not in sam_model_registry:
            raise RuntimeError(f"sam_type '{sam_type}' not found. Available: {sorted(list(sam_model_registry.keys()))}")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        sam = sam_model_registry[sam_type](checkpoint=ckpt_path)
        sam.to(self.device)
        sam.eval()
        self.predictor = SamPredictor(sam)

    def segment_from_box(self, image_bgr: np.ndarray, bbox_xyxy: Tuple[int,int,int,int]) -> np.ndarray:
        x1, y1, x2, y2 = bbox_xyxy
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)
        box = np.array([x1, y1, x2, y2], dtype=np.float32)
        masks, scores, logits = self.predictor.predict(box=box[None, :], multimask_output=False)
        return masks[0].astype(bool)

    def segment_from_box_and_point(
        self,
        image_bgr: np.ndarray,
        bbox_xyxy: Tuple[int,int,int,int],
        point_xy: Tuple[int,int]
    ) -> np.ndarray:
        x1, y1, x2, y2 = bbox_xyxy
        px, py = point_xy
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)

        box = np.array([x1, y1, x2, y2], dtype=np.float32)
        pts = np.array([[px, py]], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)

        masks, scores, logits = self.predictor.predict(
            point_coords=pts,
            point_labels=labels,
            box=box[None, :],
            multimask_output=False
        )
        return masks[0].astype(bool)
