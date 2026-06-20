# In: src/utils/helpers.py

import cv2


def resize_with_aspect_ratio(image, width):
    """
    Resizes an image to a specific width while maintaining the aspect ratio.

    Args:
        image: The source BGR image (NumPy array).
        width (int): The desired output width in pixels.

    Returns:
        The resized image.
    """
    original_height, original_width = image.shape[:2]
    if original_width == 0:
        return image  # Guard against degenerate frames
    aspect_ratio = original_height / original_width
    new_height = int(width * aspect_ratio)
    return cv2.resize(image, (width, new_height))


def reproject_to_3d(u, v, depth, intrinsics):
    """
    Reprojects a 2D pixel (u, v) with a given depth into 3D space (X, Y, Z)
    using the pinhole camera model.

    Args:
        u (int): Horizontal pixel coordinate.
        v (int): Vertical pixel coordinate.
        depth (float): Metric depth at that pixel (meters).
        intrinsics (CameraIntrinsics): Scaled camera intrinsics object.

    Returns:
        tuple[float, float, float]: (X, Y, Z) in meters.
    """
    X = (u - intrinsics.cx) * depth / intrinsics.fx
    Y = (v - intrinsics.cy) * depth / intrinsics.fy
    Z = depth
    return X, Y, Z
