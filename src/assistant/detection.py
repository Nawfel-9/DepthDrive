# In: src/assistant/detection.py

from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, config):
        model_path = config['weights_path']
        self.model = YOLO(model_path)
        print(f"Object detection model loaded from: {model_path}")

    def track_objects(self, frame, target_classes=None):
        """
        Performs object tracking on a single frame.

        Args:
            frame: The image frame to perform tracking on.
            target_classes (list, optional): A list of class IDs to track.

        Returns:
            The results from the YOLO model's track method.
        """
        # The .track() method handles both detection and tracking.
        # 'persist=True' tells the tracker to remember objects between frames.
        results = self.model.track(frame, classes=target_classes, persist=True, verbose=False)
        
        return results[0]
