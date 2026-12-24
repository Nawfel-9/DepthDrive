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
        # Start from the configured size. The application calls set_frame_size()
        # with the real frame size, which can differ (video files keep their
        # native resolution, and cameras may refuse the requested one).
        self.frame_size = None
        self.set_frame_size(config['camera']['width'], config['camera'].get('height'))

    def set_frame_size(self, width, height=None):
        """Rescales the intrinsics to the size of the frames being processed."""
        if height is None:
            height = self.calibration_height * width / self.calibration_width
        if (width, height) == self.frame_size:
            return
        self.frame_size = (width, height)

        scale = width / self.calibration_width
        
        # Apply the scale to the base parameters to get the correct values
        # for the current processing resolution.
        self.fx = self.base_fx * scale
        self.fy = self.base_fy * scale
        self.cx = self.base_cx * scale
        # A different aspect ratio is treated as a crop around the image center.
        self.cy = height / 2 + (self.base_cy - self.calibration_height / 2) * scale
        
        print(f"Intrinsics scaled for {width}x{height:g} frames.")
