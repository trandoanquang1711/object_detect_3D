from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class _CornerState:
    pts: List[Tuple[float, float]]  # length=8


class Corner2DFilter:
    """EMA-smooth 8 projected 3D corners (u,v) per track ID.

    Why this helps:
      - OBB corners can jitter a lot due to depth noise / PCA sign flips.
      - We already stabilize the 3D box, but 2D projection still flickers.
      - Smoothing corners makes the wireframe look 'Ultralytics-like'.
    """

    def __init__(self, alpha: float = 0.35, max_age: int = 30):
        self.alpha = float(alpha)
        self.max_age = int(max_age)
        self._states: Dict[int, _CornerState] = {}
        self._age: Dict[int, int] = {}

    def reset(self):
        self._states.clear()
        self._age.clear()

    def step_age(self):
        # Call once per frame to expire unused IDs.
        dead = []
        for k in list(self._age.keys()):
            self._age[k] += 1
            if self._age[k] > self.max_age:
                dead.append(k)
        for k in dead:
            self._age.pop(k, None)
            self._states.pop(k, None)

    @staticmethod
    def _to_float_pts(corners_uv: List[Optional[Tuple[int, int]]]) -> Optional[List[Tuple[float, float]]]:
        if corners_uv is None or len(corners_uv) != 8:
            return None
        out: List[Tuple[float, float]] = []
        for p in corners_uv:
            if p is None:
                return None
            out.append((float(p[0]), float(p[1])))
        return out

    @staticmethod
    def _to_int_pts(pts: List[Tuple[float, float]]) -> List[Tuple[int, int]]:
        return [(int(round(x)), int(round(y))) for (x, y) in pts]

    def update(
        self,
        object_id: Optional[int],
        corners_uv: Optional[List[Optional[Tuple[int, int]]]],
    ) -> Optional[List[Optional[Tuple[int, int]]]]:
        if object_id is None:
            return corners_uv
        oid = int(object_id)

        pts = self._to_float_pts(corners_uv)
        if pts is None:
            # if we have previous state, reuse it to avoid flicker
            st = self._states.get(oid)
            if st is None:
                return corners_uv
            self._age[oid] = 0
            return self._to_int_pts(st.pts)

        st = self._states.get(oid)
        if st is None:
            self._states[oid] = _CornerState(pts=pts)
            self._age[oid] = 0
            return self._to_int_pts(pts)

        a = self.alpha
        st.pts = [((1 - a) * p0[0] + a * p1[0], (1 - a) * p0[1] + a * p1[1]) for p0, p1 in zip(st.pts, pts)]
        self._age[oid] = 0
        return self._to_int_pts(st.pts)
