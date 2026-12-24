# In: src/application.py

import cv2
import time
import torch

# Import project modules
from src.assistant.camera import Camera
from src.assistant.detection import ObjectDetector
from src.assistant.depth import DepthEstimator
from src.assistant.intrinsics import CameraIntrinsics # Import our new class
from src.assistant.guidance import update_scale_factor
from src.utils.helpers import resize_with_aspect_ratio
from src.assistant.visualizer import draw_object_details, draw_debug_text
from src.utils.benchmark_logger import BenchmarkLogger

class DrivingAssistant:
    """
    The main class for the real-time driving assistance application.
    """
    def __init__(self, config):
        """
        Initializes the Driving Assistant application.
        """
        print("Initializing Driving Assistant...")
        self.config = config
        self._initialize_components()
        self._initialize_state()

    def _initialize_components(self):
        """Initializes all the core components (camera, models, intrinsics)."""
        camera_conf = self.config['camera']
        detection_conf = self.config.get('detection_model', {})
        depth_conf = self.config.get('depth_model', {})

        # --- REFACTOR ---
        # Create an instance of our new, dynamic intrinsics class.
        self.intrinsics = CameraIntrinsics(config=self.config)

        self.camera = Camera(config=camera_conf)
        self.detector = ObjectDetector(config=detection_conf) if detection_conf.get('enabled') else None
        self.depth_estimator = DepthEstimator(config=depth_conf) if depth_conf.get('enabled') else None
        
        self.benchmark_logger = None
        if self.depth_estimator:
            model_name = depth_conf.get('engine_path', 'unknown_depth_model')
            self.benchmark_logger = BenchmarkLogger(model_name=model_name)
        
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            print("CUDA is available. CUDNN benchmark enabled.")

    def _initialize_state(self):
        """Initializes all the state variables needed for the application loop."""
        guidance_conf = self.config['guidance']
        perf_conf = self.config['performance']

        self.frame_count = 0
        self.target_fps = perf_conf.get('target_fps', 30)
        self.target_frame_duration = 1 / self.target_fps if self.target_fps > 0 else 0
        self.prev_frame_time = time.time() # Initialize here for accurate first FPS reading

        self.scale_factor = 2000.0
        if self.depth_estimator:
            scaling_factors = guidance_conf.get('scaling_factors', {})
            model_type = self.depth_estimator.model_type
            self.scale_factor = scaling_factors.get(model_type, self.scale_factor)
            print(f"Using initial scale factor of {self.scale_factor} for '{model_type}' model.")

        self.last_detection_results = None
        self.last_depth_map = None
        self.last_detection_time = 0.0  # Capture time of the last detected frame
        self.last_depth_ms = 0.0

        # State dictionaries passed to other modules
        self.track_history = {}
        self.distance_buffer = {}
        self.smoothed_depth_history = {}

    def run(self):
        """
        Starts and runs the main application loop until the user quits.
        """
        print("Starting real-time perception... Press 'q' to quit.")
        while True:
            loop_start_time = time.time()

            ret, frame = self.camera.get_frame()
            if not ret:
                print("End of video stream or camera error.")
                break

            self._process_frame(frame)
            self._display_frame(frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("'q' pressed. Shutting down.")
                break
            
            # Optional frame rate limiting
            if self.target_frame_duration > 0:
                loop_duration = time.time() - loop_start_time
                wait_time = self.target_frame_duration - loop_duration
                if wait_time > 0:
                    time.sleep(wait_time)
        
        self._cleanup()

    def _process_frame(self, frame):
        """
        Runs the core perception pipeline on a single frame.
        """
        detection_conf = self.config.get('detection_model', {})
        self.intrinsics.set_frame_size(frame.shape[1], frame.shape[0])
        
        # Check if detection should run on this frame
        if self.detector and (self.frame_count % detection_conf.get('process_every_n_frames', 1) == 0):
            target_classes = detection_conf.get('target_classes')
            self.last_detection_results = self.detector.track_objects(frame, target_classes=target_classes)
            self.last_detection_time = self.camera.frame_time

        if self.depth_estimator:
            self.last_depth_map, self.last_depth_ms = self.depth_estimator.estimate_depth(frame)
        
        if self.last_detection_results and self.last_depth_map is not None:
            # --- REFACTOR ---
            # Pass the self.intrinsics object to the scale factor update function.
            self.scale_factor = update_scale_factor(
                self.scale_factor, self.last_detection_results, self.last_depth_map, 
                self.smoothed_depth_history, self.intrinsics
            )

    def _display_frame(self, frame):
        """
        Handles all drawing and screen updates.
        """
        annotated_frame = frame.copy()

        if self.last_detection_results:
            annotated_frame = self.last_detection_results.plot(conf=False, labels=False)
            
            if self.last_depth_map is not None:
                # --- REFACTOR ---
                # Pass the self.intrinsics object to the drawing function.
                annotated_frame = draw_object_details(
                    annotated_frame, self.last_detection_results, self.last_depth_map, 
                    self.scale_factor, self.track_history, self.distance_buffer, self.intrinsics,
                    self.last_detection_time
                )
        
        new_frame_time = time.time()
        fps = 1 / (new_frame_time - self.prev_frame_time + 1e-6)
        self.prev_frame_time = new_frame_time
        
        if self.benchmark_logger:
            self.benchmark_logger.log(self.frame_count, fps, self.last_depth_ms)
        
        display_frame = draw_debug_text(annotated_frame, fps, self.scale_factor)
        
        display_width = self.config['performance'].get('display_width', 960)
        display_frame = resize_with_aspect_ratio(display_frame, width=display_width)
        cv2.imshow("Advanced Driving Assistance", display_frame)

        self.frame_count += 1

    def _cleanup(self):
        """Releases all resources, like the camera and display windows."""
        self.camera.release()
        
        if self.benchmark_logger:
            self.benchmark_logger.close()
        
        print("Application closed successfully.")