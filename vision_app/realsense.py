from dataclasses import dataclass
import numpy as np
import pyrealsense2 as rs

@dataclass
class FrameBundle:
    color_bgr: np.ndarray
    depth_u16: np.ndarray
    depth_scale: float
    intr: rs.intrinsics

class RealSenseD435i:
    def __init__(self, w=640, h=480, fps=30):
        self.w, self.h, self.fps = w, h, fps
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        self.align = rs.align(rs.stream.color)
        self.depth_scale = 0.001
        self.intr = None

    def start(self):
        profile = self.pipeline.start(self.config)
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.intr = color_stream.get_intrinsics()

    def read(self) -> FrameBundle:
        frames = self.pipeline.wait_for_frames()
        frames = self.align.process(frames)

        c = frames.get_color_frame()
        d = frames.get_depth_frame()
        if not c or not d:
            raise RuntimeError("Missing frames from RealSense")

        color = np.asanyarray(c.get_data())
        depth = np.asanyarray(d.get_data())
        return FrameBundle(color_bgr=color, depth_u16=depth, depth_scale=self.depth_scale, intr=self.intr)

    def stop(self):
        self.pipeline.stop()
