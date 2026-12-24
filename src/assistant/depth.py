# In: src/assistant/depth.py

import torch
import time
import numpy as np
import cv2
from transformers import AutoImageProcessor

from src.assistant.trt_model import TrtModel


# --- MiDaS-specific preprocessing ---
# ImageNet statistics, as in the official MiDaS small transform.
MIDAS_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
MIDAS_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def midas_preprocess(frame):
    """Converts a BGR frame to a normalized float tensor for the MiDaS model."""
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype(np.float32) / 255.0
    img = (img - MIDAS_MEAN) / MIDAS_STD
    img = img.transpose(2, 0, 1)
    return torch.from_numpy(img).unsqueeze(0)


class DepthEstimator:
    """
    A flexible depth estimator that automatically selects the correct
    preprocessing pipeline based on the loaded model's filename.

    Supported models (detected by filename substring):
      - ``depth_anything``: Depth Anything V2 (uses HuggingFace AutoImageProcessor)
      - ``midas``:          MiDaS v2.1 Small (uses midas_preprocess)
    """

    def __init__(self, config):
        self.engine_path = config['engine_path']
        self.device = torch.device("cuda")
        self.model = TrtModel(self.engine_path)
        self.output_shape = self.model.output_shape

        # Set from the first usable frame, then kept for the whole run.
        self.depth_reference = None

        self.model_type = 'unknown'
        if 'depth_anything' in self.engine_path.lower():
            self.model_type = 'depth_anything'
            self.processor = AutoImageProcessor.from_pretrained(
                "depth-anything/Depth-Anything-V2-Small-hf"
            )
            print("Depth Anything V2 model loaded.")
        elif 'midas' in self.engine_path.lower():
            self.model_type = 'midas'
            self.processor = midas_preprocess
            print("MiDaS model loaded.")
        else:
            raise ValueError(
                f"Unknown model type in path: {self.engine_path}. "
                "Engine filename must contain 'depth_anything' or 'midas'."
            )

    def estimate_depth(self, frame):
        """
        Runs depth estimation on a single BGR frame.

        Returns:
            depth_map (np.ndarray): Inverse-depth map, float32, scaled so
                that the first frame spans up to 255, same spatial resolution as the input frame.
            inference_time_ms (float): TensorRT inference time in milliseconds.
        """
        original_height, original_width = frame.shape[:2]

        if self.model_type == 'depth_anything':
            inputs = self.processor(images=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), return_tensors="pt").to(self.device)
            processed_input = inputs['pixel_values']
        else:  # MiDaS
            processed_input = self.processor(frame).to(self.device)

        start_time = time.perf_counter()
        raw_output = self.model(processed_input)
        inference_time_ms = (time.perf_counter() - start_time) * 1000

        prediction = torch.from_numpy(raw_output).reshape(self.output_shape)

        if prediction.dim() == 2:
            prediction = prediction.unsqueeze(0).unsqueeze(0)
        elif prediction.dim() == 3:
            prediction = prediction.unsqueeze(1)

        depth_map = torch.nn.functional.interpolate(
            prediction,
            size=(original_height, original_width),
            mode="bicubic",
            align_corners=False,
        ).squeeze().cpu().numpy()

        return self._scale_depth(depth_map), inference_time_ms

    def _scale_depth(self, depth_map):
        """
        Brings both models to a similar range with one constant factor.

        Stretching every frame to its own min and max would change the meaning
        of a depth value whenever the scene changes, so the scale factor learned
        on earlier frames would no longer apply.
        """
        depth_map = np.maximum(depth_map, 0).astype(np.float32)
        if self.depth_reference is None:
            peak = float(depth_map.max())
            if peak <= 1e-6:
                return depth_map  # Blank frame: wait for a usable one
            self.depth_reference = peak
        return depth_map * (255.0 / self.depth_reference)
