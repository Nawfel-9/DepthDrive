# In: src/assistant/intrinsics.py

class CameraIntrinsics:
    """
    Manages and scales camera intrinsic parameters based on the application's
    processing resolution.
    """
    def __init__(self, config):
        """
        Initializes and scales the intrinsic parameters.

        Args:
            config (dict): The main application configuration dictionary, which
                           contains the target processing dimensions.
        """
        # --- Base Parameters ---
        # These are the intrinsic values from the camera's original calibration.
        # You should update these if you re-calibrate your camera.
        self.calibration_width = 1280
        self.calibration_height = 720
        self.base_fx = 975.0  # Focal length x from calibration
        self.base_fy = 975.0  # Focal length y from calibration
        self.base_cx = self.calibration_width / 2   # Principal point x
        self.base_cy = self.calibration_height / 2  # Principal point y

        # --- Dynamic Scaling ---
        # Get the actual processing width from the application config.
        processing_width = config['camera']['width']
        
        # Calculate the scaling factor between the calibration width and the
        # width the application is actually using for processing.
        scale = processing_width / self.calibration_width
        
        # Apply the scale to the base parameters to get the correct values
        # for the current processing resolution.
        self.fx = self.base_fx * scale
        self.fy = self.base_fy * scale
        self.cx = self.base_cx * scale
        self.cy = self.base_cy * scale
        
        print(f"Intrinsics scaled for {processing_width}p resolution.")