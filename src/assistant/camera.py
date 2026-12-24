import time

import cv2

class Camera:
    """
    A robust and optimized camera class that tries to use hardware acceleration
    but falls back to a standard backend if it fails.
    """
    def __init__(self, config):
        self.source = config['source']
        self.cap = None
        self.frame_time = 0.0  # Capture time of the last frame, in seconds
        self._frames_read = 0

        print(f"Attempting to open video source: {self.source}")
        
        # First, try to open with the hardware-accelerated V4L2 backend
        try:
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
            if not self.cap.isOpened():
                raise IOError("V4L2 backend failed to open the source.")
            print("Successfully opened with V4L2 backend.")
        except (IOError, Exception):
            print("V4L2 backend failed. Falling back to default backend...")
            self.cap = cv2.VideoCapture(self.source)
            if not self.cap.isOpened():
                raise IOError(f"Cannot open video source: {self.source} with any backend.")
            print("Successfully opened with default backend.")

        # Files are timed by their own frame rate; live sources by the clock.
        frame_total = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        file_fps = self.cap.get(cv2.CAP_PROP_FPS)
        is_file = not isinstance(self.source, int) and frame_total > 0 and file_fps > 0
        self.file_fps = file_fps if is_file else None

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, config.get('buffer_size', 1))
        
        if isinstance(self.source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config['width'])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config['height'])
            self.cap.set(cv2.CAP_PROP_FPS, config.get('fps', 30))
        
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))

    def get_frame(self):
        ret, frame = self.cap.read()
        if ret:
            if self.file_fps:
                self.frame_time = self._frames_read / self.file_fps
            else:
                self.frame_time = time.monotonic()
            self._frames_read += 1
        return ret, frame

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
        print("Video source released and windows closed.")
