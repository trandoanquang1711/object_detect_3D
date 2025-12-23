import queue
from dataclasses import dataclass
import cv2

@dataclass
class ClickEvent:
    x: int
    y: int
    button: str  # "left" or "right"

class ClickQueue:
    def __init__(self):
        self.q: "queue.Queue[ClickEvent]" = queue.Queue()

    def callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.q.put(ClickEvent(x, y, "left"))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.q.put(ClickEvent(x, y, "right"))

    def pop_all(self):
        out = []
        while not self.q.empty():
            out.append(self.q.get_nowait())
        return out
