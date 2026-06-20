# In: src/assistant/detection.py

from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, config):
        model_path = config['weights_path']
        self.model = YOLO(model_path)
        self.conf = config.get('confidence_threshold', 0.25)
        print(f"Object detection model loaded from: {model_path}")
        print(f"Confidence threshold: {self.conf}")

    def track_objects(self, frame, target_classes=None):
        """
        Performs object tracking on a single frame.

        Args:
            frame: The image frame to perform tracking on.
            target_classes (list, optional): A list of COCO class IDs to track.

        Returns:
            The results from the YOLO model's track method.
        """
        # 'persist=True' tells the tracker to maintain object IDs between frames.
        results = self.model.track(
            frame,
            classes=target_classes,
            conf=self.conf,
            persist=True,
            verbose=False,
        )
        return results[0]
