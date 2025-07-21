import torch
import time
import numpy as np
import cv2
from transformers import AutoImageProcessor
import tensorrt as trt

# --- MiDaS-specific preprocessing function ---
def midas_preprocess(frame):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    return torch.from_numpy(img).unsqueeze(0)

class TrtModel:
    """
    A generic TensorRT model wrapper.
    """
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs, self.bindings, self.stream = [], [], [], torch.cuda.Stream()
        
        self.output_shape = None

        for binding in self.engine:
            shape = self.engine.get_binding_shape(binding)
            size = trt.volume(shape)
            dtype = trt.nptype(self.engine.get_binding_dtype(binding))
            host_mem = np.empty(size, dtype=dtype)
            device_mem = torch.empty(size, dtype=torch.float32, device='cuda')
            self.bindings.append(int(device_mem.data_ptr()))
            if self.engine.binding_is_input(binding):
                self.inputs.append({'host': host_mem, 'device': device_mem})
            else:
                self.outputs.append({'host': host_mem, 'device': device_mem})
                self.output_shape = tuple(shape)

    def __call__(self, x):
        self.inputs[0]['device'].copy_(x.flatten())
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        return self.outputs[0]['device'].cpu().numpy()


class DepthEstimator:
    """
    A flexible depth estimator that automatically uses the correct
    pre-processing and output shapes based on the loaded model.
    """
    def __init__(self, config):
        self.engine_path = config['engine_path']
        self.device = torch.device("cuda")
        self.model = TrtModel(self.engine_path)
        
        self.output_shape = self.model.output_shape
        
        self.model_type = 'unknown'
        if 'depth_anything' in self.engine_path.lower():
            self.model_type = 'depth_anything'
            self.processor = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
            print("Depth Anything V2 model loaded.")
        elif 'midas' in self.engine_path.lower():
            self.model_type = 'midas'
            self.processor = midas_preprocess
            print("MiDaS model loaded.")
        else:
            raise ValueError(f"Unknown model type in path: {self.engine_path}. Please use 'depth_anything' or 'midas' in the filename.")

    def estimate_depth(self, frame):
        """
        Estimates depth and ensures the output is a properly scaled INVERSE depth map.
        """
        original_height, original_width = frame.shape[:2]

        if self.model_type == 'depth_anything':
            inputs = self.processor(images=frame, return_tensors="pt").to(self.device)
            processed_input = inputs['pixel_values']
        else: # Assumes MiDaS
            processed_input = self.processor(frame).to(self.device)

        start_time = time.perf_counter()
        raw_output = self.model(processed_input)
        end_time = time.perf_counter()
        inference_time_ms = (end_time - start_time) * 1000
        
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
        
        # --- FINAL FIX ---
        # Both models output inverse depth, so we apply the same logic to both:
        # Normalize their outputs to a consistent 0-255 range for the guidance module.
        depth_map = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_32F)
        
        return depth_map, inference_time_ms