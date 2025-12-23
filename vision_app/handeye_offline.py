"""Offline hand-eye calibration helper (OpenCV).

This script is **optional**. It's meant to help you later when you
collect pose pairs for UR5 + camera.

Input JSON format:
{
  "mode": "eye_in_hand" | "eye_to_hand",
  "samples": [
    {
      "T_base_ee": [[4x4]],     # from robot forward kinematics / TF
      "T_cam_target": [[4x4]]   # from ArUco/Charuco/AprilTag pose estimation
    }
  ]
}

Outputs:
 - For eye_in_hand: T_ee_cam (end-effector <- camera)
 - For eye_to_hand: T_base_cam (robot base <- camera) using OpenCV's
   calibrateRobotWorldHandEye.

Refs:
 - OpenCV: calibrateHandEye / calibrateRobotWorldHandEye
"""

from __future__ import annotations

import argparse
import json
from typing import List, Tuple

import numpy as np
import cv2


def _Rt(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R = np.asarray(T[:3, :3], dtype=np.float64)
    t = np.asarray(T[:3, 3], dtype=np.float64).reshape(3, 1)
    return R, t


def _load(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mode = data.get("mode", "eye_in_hand")
    samples = data.get("samples", [])
    if not samples:
        raise ValueError("No samples in JSON")
    T_bee = [np.asarray(s["T_base_ee"], dtype=np.float64) for s in samples]
    T_ct = [np.asarray(s["T_cam_target"], dtype=np.float64) for s in samples]
    return mode, T_bee, T_ct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="pose pairs JSON")
    ap.add_argument("--method", default="Tsai", help="Tsai|Park|Horaud|Andreff|Daniilidis")
    args = ap.parse_args()

    mode, T_base_ee, T_cam_target = _load(args.json)

    methods = {
        "Tsai": cv2.CALIB_HAND_EYE_TSAI,
        "Park": cv2.CALIB_HAND_EYE_PARK,
        "Horaud": cv2.CALIB_HAND_EYE_HORAUD,
        "Andreff": cv2.CALIB_HAND_EYE_ANDREFF,
        "Daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    m = methods.get(args.method, cv2.CALIB_HAND_EYE_TSAI)

    # Build lists for OpenCV
    R_gripper2base = []
    t_gripper2base = []
    R_target2cam = []
    t_target2cam = []

    for T_bee, T_ct in zip(T_base_ee, T_cam_target):
        # OpenCV calibrateHandEye expects gripper->base (not base->gripper)
        T_ee_base = np.linalg.inv(T_bee)
        Rg, tg = _Rt(T_ee_base)
        Rt, tt = _Rt(T_ct)  # target->cam
        R_gripper2base.append(Rg)
        t_gripper2base.append(tg)
        R_target2cam.append(Rt)
        t_target2cam.append(tt)

    if mode == "eye_in_hand":
        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_gripper2base,
            t_gripper2base,
            R_target2cam,
            t_target2cam,
            method=m,
        )
        T_cam_gripper = np.eye(4, dtype=np.float64)
        T_cam_gripper[:3, :3] = R_cam2gripper
        T_cam_gripper[:3, 3] = t_cam2gripper.reshape(3)
        T_gripper_cam = np.linalg.inv(T_cam_gripper)

        print(json.dumps({"T_ee_cam": T_gripper_cam.tolist()}, indent=2))
        return

    # eye_to_hand: camera is fixed; target attached to ee.
    # OpenCV provides calibrateRobotWorldHandEye for this scenario.
    # Here we assume "world" frame is the calibration target frame (same as target).
    R_base2gripper = []
    t_base2gripper = []
    R_world2cam = []
    t_world2cam = []
    for T_bee, T_ct in zip(T_base_ee, T_cam_target):
        Rbg, tbg = _Rt(T_bee)
        Rwc, twc = _Rt(T_ct)
        R_base2gripper.append(Rbg)
        t_base2gripper.append(tbg)
        R_world2cam.append(Rwc)
        t_world2cam.append(twc)

    R_base2world, t_base2world, R_gripper2cam, t_gripper2cam = cv2.calibrateRobotWorldHandEye(
        R_world2cam,
        t_world2cam,
        R_base2gripper,
        t_base2gripper,
        method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH,
    )

    T_base_world = np.eye(4, dtype=np.float64)
    T_base_world[:3, :3] = R_base2world
    T_base_world[:3, 3] = t_base2world.reshape(3)

    T_gripper_cam = np.eye(4, dtype=np.float64)
    T_gripper_cam[:3, :3] = R_gripper2cam
    T_gripper_cam[:3, 3] = t_gripper2cam.reshape(3)

    print(json.dumps({
        "T_base_world": T_base_world.tolist(),
        "T_gripper_cam": T_gripper_cam.tolist(),
        "note": "In eye_to_hand, you typically publish a static T_base_cam. Derive it from your setup and these results.",
    }, indent=2))


if __name__ == "__main__":
    main()
