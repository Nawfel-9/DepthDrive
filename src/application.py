import time

import cv2

from src.assistant.camera import Camera
from src.assistant.depth import DepthEstimator
from src.assistant.detection import ObjectDetector
from src.assistant.guidance import Guidance
from src.assistant.intrinsics import CameraIntrinsics
from src.assistant.visualizer import draw_objects, draw_status
from src.utils.benchmark_logger import BenchmarkLogger
from src.utils.helpers import resize_to_width


class DrivingAssistant:
    """Reads frames, measures the objects in them and shows the result."""

    def __init__(self, config):
        detection, depth = config["detection_model"], config["depth_model"]
        self.camera = Camera(config["camera"])
        self.intrinsics = CameraIntrinsics(config["calibration"])
        self.detector = ObjectDetector(detection) if detection["enabled"] else None
        self.depth_estimator = DepthEstimator(depth["engine_path"]) if depth["enabled"] else None
        self.guidance = Guidance(self.intrinsics, depth["initial_scale"])
        self.logger = BenchmarkLogger(depth["engine_path"]) if depth["enabled"] else None

        self.process_every = detection["process_every_n_frames"]
        self.display_width = config["performance"]["display_width"]
        target_fps = config["performance"]["target_fps"]
        self.min_frame_time = 1 / target_fps if target_fps > 0 else 0

        # Last measurements, drawn again on the frames that are not processed.
        self.detections = None
        self.objects = []
        self.depth_ms = 0.0

    def run(self):
        """Runs until the video ends or the user presses q."""
        print("Press 'q' to quit.")
        frame_number = 0
        previous = time.perf_counter()
        try:
            while True:
                start = time.perf_counter()
                ok, frame = self.camera.get_frame()
                if not ok:
                    print("End of the video, or camera error.")
                    break

                if frame_number % self.process_every == 0:
                    self.process(frame)

                now = time.perf_counter()
                fps, previous = 1 / max(now - previous, 1e-6), now
                if self.logger:
                    self.logger.log(frame_number, fps, self.depth_ms)
                cv2.imshow("DepthDrive", self.draw(frame, fps))
                frame_number += 1

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                time.sleep(max(0.0, self.min_frame_time - (time.perf_counter() - start)))
        finally:
            self.camera.release()
            cv2.destroyAllWindows()
            if self.logger:
                self.logger.close()

    def process(self, frame):
        """Runs the two networks on one frame and measures the objects."""
        depth_map = None
        if self.detector:
            self.detections = self.detector.track(frame)
        if self.depth_estimator:
            depth_map, self.depth_ms = self.depth_estimator.estimate(frame)
        if self.detections is not None and depth_map is not None:
            height, width = frame.shape[:2]
            self.intrinsics.set_frame_size(width, height)
            self.objects = self.guidance.update(self.detections, depth_map, self.camera.frame_time)

    def draw(self, frame, fps):
        if self.detections is not None:
            frame = self.detections.plot(conf=False, labels=False, img=frame)
        draw_objects(frame, self.objects)
        draw_status(frame, fps, self.guidance.scale)
        return resize_to_width(frame, self.display_width)
