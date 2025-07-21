import cv2
import torch
import numpy as np
import tensorrt as trt
from transformers import AutoImageProcessor

# --- NEW: A simplified Kalman Filter for 2D data ---
class KalmanFilter2D:
    """
    A simplified Kalman Filter implementation that operates on a 2D NumPy array.
    """
    def __init__(self, process_noise, measurement_noise):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.state = None
        self.error_covariance = None

    def update(self, measurement):
        # If this is the first frame, initialize the state
        if self.state is None:
            self.state = measurement
            self.error_covariance = np.ones_like(self.state) * 1e5 # Start with high uncertainty
            return self.state

        # --- Predict Step ---
        # We assume the state doesn't change on its own, but our uncertainty increases.
        self.error_covariance += self.process_noise
        
        # --- Correct Step ---
        # Calculate Kalman Gain
        kalman_gain = self.error_covariance / (self.error_covariance + self.measurement_noise)
        
        # Update the state with the new measurement
        self.state += kalman_gain * (measurement - self.state)
        
        # Update our uncertainty
        self.error_covariance = (1 - kalman_gain) * self.error_covariance
        
        return self.state

# --- (The TrtModel and load_depth_model functions are unchanged) ---
class TrtModel:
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

def load_depth_model(engine_path):
    print(f"Loading TensorRT engine from: {engine_path}")
    try:
        model = TrtModel(engine_path)
        processor = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
        device = torch.device("cuda")
        print("Model and processor loaded successfully.")
        return model, processor, device
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None

def main():
    engine_file_path = "models/depth_anything_v2_small.engine"
    model, processor, device = load_depth_model(engine_file_path)
    if model is None: return

    video_source = "data/raw/vid_test2.mp4"
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{video_source}'")
        return

    previous_filtered_map = None
    
    # --- NEW: Initialize the Kalman Filter ---
    # You can tune these noise values.
    # Lower process_noise = smoother, but slower to adapt.
    # Lower measurement_noise = trusts the model more, less smoothing.
    kalman_filter = KalmanFilter2D(process_noise=1e-5, measurement_noise=1e-4)

    cv2.namedWindow("Depth Analysis", cv2.WINDOW_NORMAL)
    
    # ... (Video writer setup is unchanged) ...
    source_fps = cap.get(cv2.CAP_PROP_FPS); source_fps = 24 if source_fps == 0 else source_fps
    display_width = 1280
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    aspect_ratio = source_height / source_width
    display_height = int(display_width * (aspect_ratio / 2))
    output_filename = "depth_analysis_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_video = cv2.VideoWriter(output_filename, fourcc, source_fps, (display_width, display_height))
    print(f"Recording output to {output_filename}...")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # --- Depth Estimation (Unchanged) ---
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = processor(images=img_rgb, return_tensors="pt")
        processed_input = inputs['pixel_values'].to(device)
        raw_output = model(processed_input)
        prediction = torch.from_numpy(raw_output).reshape(model.output_shape)
        if prediction.dim() == 2: prediction = prediction.unsqueeze(0).unsqueeze(0)
        elif prediction.dim() == 3: prediction = prediction.unsqueeze(1)
        prediction_resized = torch.nn.functional.interpolate(prediction, size=frame.shape[:2], mode="bicubic", align_corners=False).squeeze()
        current_depth_map = prediction_resized.cpu().numpy()

        # --- MODIFIED: Apply Kalman Filter ---
        filtered_depth_map = kalman_filter.update(current_depth_map)

        # All subsequent operations now use the FILTERED map
        depth_normalized = cv2.normalize(filtered_depth_map, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        depth_heatmap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
        
        if previous_filtered_map is not None:
            delta = cv2.absdiff(filtered_depth_map, previous_filtered_map)
            min_delta, max_delta, _, _ = cv2.minMaxLoc(delta)
            mean_delta = np.mean(delta)
            delta_normalized = cv2.normalize(delta, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
            delta_heatmap = cv2.applyColorMap(delta_normalized, cv2.COLORMAP_VIRIDIS)
            stats_text = f"Min: {min_delta:.2f} | Mean: {mean_delta:.2f} | Max: {max_delta:.2f}"
            cv2.putText(delta_heatmap, stats_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            delta_heatmap = np.zeros_like(depth_heatmap)
            cv2.putText(delta_heatmap, "Calculating variation...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        previous_filtered_map = filtered_depth_map.copy()

        # --- Display and Save (Unchanged) ---
        combined_view = np.hstack((depth_heatmap, delta_heatmap))
        larger_display = cv2.resize(combined_view, (display_width, display_height))
        output_video.write(larger_display)
        cv2.imshow("Depth Analysis", larger_display)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

    output_video.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Video saved successfully as {output_filename}")

if __name__ == '__main__':
    main()