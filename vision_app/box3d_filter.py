import itertools
import numpy as np


def _orthonormalize(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        Rn[:, 2] *= -1.0
    return Rn


def align_rotation(prev_R: np.ndarray, R: np.ndarray):
    """
    PCA hay bị:
      - flip dấu trục
      - swap trục khi eigenvalues gần nhau
    => thử 6 hoán vị trục + chọn dấu để khớp prev_R tốt nhất.
    """
    prev_R = np.asarray(prev_R, np.float32)
    R = np.asarray(R, np.float32)

    best_score = -1e18
    best = R
    best_perm = (0, 1, 2)

    for perm in itertools.permutations([0, 1, 2]):
        Rp = R[:, perm]

        # choose sign so that dot(prev, Rp) >= 0 per axis
        dots = np.sum(prev_R * Rp, axis=0)
        S = np.sign(dots)
        S[S == 0] = 1.0
        Rp2 = Rp * S

        score = float(np.sum(prev_R * Rp2))
        if score > best_score:
            best_score = score
            best = Rp2
            best_perm = perm

    return _orthonormalize(best), best_perm


class Box3DFilter:
    def __init__(self, alpha: float = 0.20, rot_alpha: float = 0.12):
        self.alpha = float(alpha)
        self.rot_alpha = float(rot_alpha)
        self.center = None   # (3,)
        self.extent = None   # (3,)
        self.R = None        # (3,3)

    def reset(self):
        self.center = None
        self.extent = None
        self.R = None

    def update(self, obb3d: dict) -> dict:
        c = np.array(obb3d["center"], np.float32)
        e = np.array(obb3d["extent"], np.float32)
        Rn = np.array(obb3d["R"], np.float32)

        Rn = _orthonormalize(Rn)

        perm = (0, 1, 2)
        if self.R is not None:
            Rn, perm = align_rotation(self.R, Rn)
            # IMPORTANT: if we permute axes of R, we must permute extents too
            e = e[list(perm)]

        if self.center is None:
            self.center = c
            self.extent = e
            self.R = Rn
        else:
            a = self.alpha
            self.center = (1 - a) * self.center + a * c
            self.extent = (1 - a) * self.extent + a * e

            b = self.rot_alpha
            Rmix = (1 - b) * self.R + b * Rn
            self.R = _orthonormalize(Rmix)

        return {
            "center": [float(self.center[0]), float(self.center[1]), float(self.center[2])],
            "R": [[float(self.R[0, 0]), float(self.R[0, 1]), float(self.R[0, 2])],
                  [float(self.R[1, 0]), float(self.R[1, 1]), float(self.R[1, 2])],
                  [float(self.R[2, 0]), float(self.R[2, 1]), float(self.R[2, 2])]],
            "extent": [float(self.extent[0]), float(self.extent[1]), float(self.extent[2])],
            "points": int(obb3d.get("points", 0)),
        }
