import time

import cv2
import numpy as np
import torch

from src.assistant.trt_model import TrtModel

# Both Depth Anything V2 and MiDaS expect images normalized with these ImageNet values.
IMAGE_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGE_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(frame, height, width):
    """Converts a BGR frame to a normalized 1x3xHxW tensor of the size the model expects."""
    image = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_CUBIC)
    image = (image.astype(np.float32) / 255 - IMAGE_MEAN) / IMAGE_STD
    return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)


class DepthEstimator:
    """Relative depth of every pixel: a higher value means closer."""

    def __init__(self, engine_path):
        self.model = TrtModel(engine_path)
        self.input_size = self.model.input_shape[-2:]
        self.peak = None  # Largest value of the first usable frame

    def estimate(self, frame):
        """Returns the depth map at the size of the frame, and the inference time in ms."""
        tensor = preprocess(frame, *self.input_size)
        start = time.perf_counter()
        output = self.model(tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000

        depth = torch.nn.functional.interpolate(
            output.reshape(1, 1, *output.shape[-2:]), size=frame.shape[:2], mode="bicubic", align_corners=False
        )
        return self.rescale(depth[0, 0].cpu().numpy()), elapsed_ms

    def rescale(self, depth):
        """
        Brings both models to a similar range with one constant factor.

        Stretching every frame to its own min and max would change the meaning of a
        depth value whenever the scene changes, so the scale learned on earlier frames
        would no longer apply.
        """
        depth = np.maximum(depth, 0).astype(np.float32)
        if self.peak is None:
            if depth.max() <= 1e-6:
                return depth  # Blank frame: wait for a usable one
            self.peak = float(depth.max())
        return depth * (255 / self.peak)
