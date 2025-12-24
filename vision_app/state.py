from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any


@dataclass
class AppState:
    quit: bool = False
    frame_idx: int = 0

    # control
    target: Optional[str] = None
    mode_track: bool = True
    force_update: bool = False
    miss_count: int = 0

    # detections (tracked)
    det_bboxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    det_scores: List[float] = field(default_factory=list)
    det_ids: List[int] = field(default_factory=list)

    # selected instance (persistent by track id)
    selected_idx: Optional[int] = None
    selected_tid: Optional[int] = None
    selected_bbox: Optional[Tuple[int, int, int, int]] = None
    selected_score: Optional[float] = None
    selected_mask: Optional[Any] = None  # np.ndarray bool
    mask_bbox: Optional[Tuple[int, int, int, int]] = None  # bbox tại lúc tạo mask gần nhất

    # click-to-refine
    last_click: Optional[Tuple[int, int]] = None
    refine_point: Optional[Tuple[int, int]] = None
    refine_pending: bool = False

    # geometry
    center_uv: Optional[Tuple[int, int]] = None
    depth_m: Optional[float] = None
    xyz_m: Optional[Tuple[float, float, float]] = None

    # optional: pose in robot base frame
    xyz_base_m: Optional[Tuple[float, float, float]] = None

    # 3D boxes (keep across frames for stability)
    aabb3d_m: Optional[Dict[str, Any]] = None
    obb3d_m: Optional[Dict[str, Any]] = None

    def clear_overlay(self):
        self.det_bboxes = []
        self.det_scores = []
        self.det_ids = []

        self.selected_idx = None
        self.selected_tid = None
        self.selected_bbox = None
        self.selected_score = None
        self.selected_mask = None
        self.mask_bbox = None

        self.last_click = None
        self.refine_point = None
        self.refine_pending = False

        self.center_uv = None
        self.depth_m = None
        self.xyz_m = None
        self.xyz_base_m = None

        self.aabb3d_m = None
        self.obb3d_m = None

        self.force_update = False
        self.miss_count = 0
