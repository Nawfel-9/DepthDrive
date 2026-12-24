from ultralytics import YOLO


class ObjectDetector:
    """Finds objects with YOLO and gives each one a number that lasts between frames."""

    def __init__(self, config):
        self.model = YOLO(config["weights_path"], task="segment")
        self.confidence = config["confidence_threshold"]
        self.classes = config["target_classes"]

    def track(self, frame):
        # persist=True keeps the tracker's memory from one call to the next.
        return self.model.track(
            frame, classes=self.classes, conf=self.confidence, persist=True, verbose=False
        )[0]
