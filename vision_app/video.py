from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class VideoFrame:
    bgr: np.ndarray

class VideoSource:
    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

    def read(self) -> VideoFrame:
        ok, frame = self.cap.read()
        if not ok:
            # loop lại từ đầu để test liên tục
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("Failed to read video frame")
        return VideoFrame(bgr=frame)

    def stop(self):
        self.cap.release()
