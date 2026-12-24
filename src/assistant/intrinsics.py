class CameraIntrinsics:
    """
    Focal length and image center, in pixels of the frames being processed.

    A calibration is valid for one image size. set_frame_size() converts it to another.
    """

    def __init__(self, calibration):
        self.calibration = calibration
        self.set_frame_size(calibration["width"], calibration["height"])

    def set_frame_size(self, width, height):
        base = self.calibration
        ratio = width / base["width"]
        self.fx = base["fx"] * ratio
        self.fy = base["fy"] * ratio
        self.cx = base["cx"] * ratio
        # A different aspect ratio is treated as a crop around the image center.
        self.cy = height / 2 + (base["cy"] - base["height"] / 2) * ratio

    def to_3d(self, u, v, depth):
        """Position in meters of the pixel (u, v) seen at the given depth."""
        return (u - self.cx) * depth / self.fx, (v - self.cy) * depth / self.fy, depth
