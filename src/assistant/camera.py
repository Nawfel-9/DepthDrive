import time

import cv2


class Camera:
    """A webcam, stream or video file, with the capture time of each frame."""

    def __init__(self, config):
        source = config["source"]
        # V4L2 is the fast path on a Jetson. Elsewhere, OpenCV picks a backend.
        self.capture = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not self.capture.isOpened():
            self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise IOError(f"Cannot open the video source: {source}")

        self.frame_time = 0.0  # Capture time of the last frame, in seconds
        self.frames_read = 0
        self.file_fps = None
        if isinstance(source, int):
            # MJPG first: many webcams only reach full speed in this format.
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, config["width"])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config["height"])
            self.capture.set(cv2.CAP_PROP_FPS, config["fps"])
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, config["buffer_size"])
        elif self.capture.get(cv2.CAP_PROP_FRAME_COUNT) > 0:
            # Files are timed by their own frame rate, live sources by the clock.
            self.file_fps = self.capture.get(cv2.CAP_PROP_FPS) or None

    def get_frame(self):
        ok, frame = self.capture.read()
        if ok:
            self.frame_time = self.frames_read / self.file_fps if self.file_fps else time.monotonic()
            self.frames_read += 1
        return ok, frame

    def release(self):
        self.capture.release()
