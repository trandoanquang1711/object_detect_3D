from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import numpy as np
import cv2


@dataclass
class SmoothState:
    depth: float = 0.5
    ox: float = 20.0
    oy: float = 20.0


class Pseudo3DBoxDrawer:
    """
    Pseudo-3D bbox:
      - Front face = 2D bbox
      - Back face  = bbox shifted by (ox, -oy)
      - Fill top + right faces with alpha
      - EMA smoothing per object_id
    """

    def __init__(
        self,
        depth_is_far: bool = True,
        min_offset: int = 10,
        max_offset: int = 60,
        alpha_ema: float = 0.35,
        face_alpha: float = 0.28,
        max_age: int = 60,
    ):
        self.depth_is_far = bool(depth_is_far)
        self.min_offset = int(min_offset)
        self.max_offset = int(max_offset)
        self.alpha_ema = float(alpha_ema)
        self.face_alpha = float(face_alpha)
        self._smooth: Dict[int, SmoothState] = {}
        self._age: Dict[int, int] = {}
        self.max_age = int(max_age)

    def reset(self):
        self._smooth.clear()
        self._age.clear()

    def step_age(self):
        """Call once per frame to expire states of disappeared IDs."""
        dead = []
        for k in list(self._age.keys()):
            self._age[k] += 1
            if self._age[k] > self.max_age:
                dead.append(k)
        for k in dead:
            self._age.pop(k, None)
            self._smooth.pop(k, None)

    @staticmethod
    def _clamp01(x: float) -> float:
        return float(max(0.0, min(1.0, x)))

    @staticmethod
    def _shade(color_bgr: Tuple[int, int, int], k: float) -> Tuple[int, int, int]:
        b, g, r = color_bgr
        return (int(b * k), int(g * k), int(r * k))

    def _depth_to_offset(self, bbox_xyxy, depth_norm: float) -> Tuple[int, int]:
        x1, y1, x2, y2 = bbox_xyxy
        w = max(1.0, (x2 - x1))
        h = max(1.0, (y2 - y1))

        d = self._clamp01(depth_norm)
        near_factor = (1.0 - d) if self.depth_is_far else d

        ox = int(w * 0.28 * near_factor)
        oy = int(h * 0.28 * near_factor)

        ox = max(self.min_offset, min(self.max_offset, ox))
        oy = max(self.min_offset, min(self.max_offset, oy))
        return ox, oy

    def _ema(self, object_id: Optional[int], depth_norm: Optional[float], ox: int, oy: int) -> Tuple[float, float, float]:
        d_in = 0.5 if depth_norm is None else float(depth_norm)
        d = self._clamp01(d_in)
        if object_id is None:
            return d, float(ox), float(oy)

        oid = int(object_id)
        self._age[oid] = 0  # reset age when seen

        st = self._smooth.get(oid)
        if st is None:
            st = SmoothState(depth=d, ox=float(ox), oy=float(oy))
            self._smooth[oid] = st
            return st.depth, st.ox, st.oy

        a = self.alpha_ema
        if depth_norm is not None:
            st.depth = (1 - a) * st.depth + a * d
        st.ox = (1 - a) * st.ox + a * float(ox)
        st.oy = (1 - a) * st.oy + a * float(oy)
        return st.depth, st.ox, st.oy

    # --- phần draw(...) giữ nguyên như file của bạn ---
    def draw(
        self,
        image_bgr: np.ndarray,
        bbox_xyxy: Tuple[int, int, int, int],
        depth_norm: Optional[float],
        label: str = "",
        score: Optional[float] = None,
        object_id: Optional[int] = None,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
        draw_ground: bool = False,
    ) -> np.ndarray:
        img = image_bgr
        H, W = img.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]

        x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W - 1, x2))
        y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return img

        # choose usable depth
        if depth_norm is None and object_id is not None and int(object_id) in self._smooth:
            d_use = self._smooth[int(object_id)].depth
        else:
            d_use = 0.5 if depth_norm is None else float(depth_norm)

        ox, oy = self._depth_to_offset((x1, y1, x2, y2), float(d_use))
        _, ox_s, oy_s = self._ema(object_id, depth_norm, ox, oy)
        ox_i = int(round(ox_s))
        oy_i = int(round(oy_s))

        f_tl, f_tr, f_br, f_bl = (x1, y1), (x2, y1), (x2, y2), (x1, y2)
        b_tl = (x1 + ox_i, y1 - oy_i)
        b_tr = (x2 + ox_i, y1 - oy_i)
        b_br = (x2 + ox_i, y2 - oy_i)
        b_bl = (x1 + ox_i, y2 - oy_i)

        overlay = img.copy()
        top_face = np.array([f_tl, f_tr, b_tr, b_tl], np.int32).reshape((-1, 1, 2))
        right_face = np.array([f_tr, f_br, b_br, b_tr], np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [top_face], color)
        cv2.fillPoly(overlay, [right_face], self._shade(color, 0.70))
        cv2.addWeighted(overlay, self.face_alpha, img, 1.0 - self.face_alpha, 0, img)

        # outline
        cv2.rectangle(img, f_tl, f_br, color, thickness)
        for p, q in [(f_tl, b_tl), (f_tr, b_tr), (f_br, b_br), (f_bl, b_bl)]:
            cv2.line(img, p, q, color, thickness)
        for p, q in [(b_tl, b_tr), (b_tr, b_br), (b_br, b_bl), (b_bl, b_tl)]:
            cv2.line(img, p, q, color, thickness)

        # label text
        txt = label
        if object_id is not None:
            txt = f"ID:{int(object_id)} " + txt
        if score is not None:
            txt = f"{txt} {float(score):.2f}".strip()
        if txt.strip():
            ty = max(18, y1 - 10)
            cv2.putText(img, txt, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if draw_ground:
            cx = int((x1 + x2) / 2)
            gy = min(H - 1, y2 + int((y2 - y1) * 0.18))
            cv2.line(img, (cx, y2), (cx, gy), color, thickness)
            cv2.circle(img, (cx, gy), max(2, thickness + 1), color, -1)

        return img
