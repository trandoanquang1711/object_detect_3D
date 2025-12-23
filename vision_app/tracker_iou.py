from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

# Flexible import so the repo works both as a package and as a standalone folder.
try:  # pragma: no cover
    from .yoloworld import iou_xyxy
except Exception:  # pragma: no cover
    from yoloworld import iou_xyxy


@dataclass
class Track:
    tid: int
    bbox: Tuple[int, int, int, int]
    score: float
    age: int = 0  # frames since last update (in "tracker ticks")
    hits: int = 1


def _ema_bbox(prev: Tuple[int, int, int, int], cur: Tuple[int, int, int, int], a: float) -> Tuple[int, int, int, int]:
    """EMA on bbox coordinates to reduce jitter (a in [0..1])."""
    if a <= 0.0:
        return prev
    if a >= 1.0:
        return cur
    x1 = int(round((1 - a) * prev[0] + a * cur[0]))
    y1 = int(round((1 - a) * prev[1] + a * cur[1]))
    x2 = int(round((1 - a) * prev[2] + a * cur[2]))
    y2 = int(round((1 - a) * prev[3] + a * cur[3]))
    return (x1, y1, x2, y2)


class IoUTracker:
    """Tiny IoU tracker with optional bbox smoothing."""

    def __init__(
        self,
        iou_thr: float = 0.35,
        max_age: int = 15,
        min_hits: int = 2,
        smooth_alpha: float = 0.45,
    ):
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.smooth_alpha = float(max(0.0, min(0.95, smooth_alpha)))

        self.tracks: List[Track] = []
        self._next_id = 1

    def reset(self):
        self.tracks = []
        self._next_id = 1

    def update(self, dets: List[Tuple[Tuple[int, int, int, int], float]]) -> List[Track]:
        # age all
        for t in self.tracks:
            t.age += 1

        used_det = set()
        used_trk = set()

        # build iou pairs
        pairs = []
        for di, (dbox, _) in enumerate(dets):
            for ti, t in enumerate(self.tracks):
                pairs.append((float(iou_xyxy(dbox, t.bbox)), di, ti))
        pairs.sort(reverse=True, key=lambda x: x[0])

        # greedy match
        for iou, di, ti in pairs:
            if iou < self.iou_thr:
                break
            if di in used_det or ti in used_trk:
                continue

            used_det.add(di)
            used_trk.add(ti)

            dbox, dsc = dets[di]
            t = self.tracks[ti]

            # smooth bbox to reduce jitter / duplicate IDs
            t.bbox = _ema_bbox(t.bbox, dbox, self.smooth_alpha)
            t.score = float(dsc)
            t.age = 0
            t.hits += 1

        # new tracks
        for di, (dbox, dsc) in enumerate(dets):
            if di in used_det:
                continue
            self.tracks.append(Track(tid=self._next_id, bbox=dbox, score=float(dsc), age=0, hits=1))
            self._next_id += 1

        # drop old
        self.tracks = [t for t in self.tracks if t.age <= self.max_age]
        return self.tracks
