from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import numpy as np


def load_T_json(path: str) -> np.ndarray:
    """Load a 4x4 homogeneous transform from a JSON file.

    Supported formats:
      1) {"T": [[...4x4...]]}
      2) {"R": [[...3x3...]], "t": [tx,ty,tz]}
      3) [[...4x4...]]
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        T = np.array(data, dtype=np.float64)
    elif isinstance(data, dict) and "T" in data:
        T = np.array(data["T"], dtype=np.float64)
    elif isinstance(data, dict) and "R" in data and "t" in data:
        R = np.array(data["R"], dtype=np.float64)
        t = np.array(data["t"], dtype=np.float64).reshape(3)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = t
    else:
        raise ValueError(f"Unsupported transform JSON format: {path}")

    if T.shape != (4, 4):
        raise ValueError(f"Transform must be 4x4, got {T.shape}")
    return T


def rot_from_T(T: np.ndarray) -> np.ndarray:
    return np.asarray(T[:3, :3], dtype=np.float64)


def transform_point(T: np.ndarray, p_xyz: Tuple[float, float, float]) -> Tuple[float, float, float]:
    p = np.array([p_xyz[0], p_xyz[1], p_xyz[2], 1.0], dtype=np.float64)
    q = T @ p
    return float(q[0]), float(q[1]), float(q[2])


def invert_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti
