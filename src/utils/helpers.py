# In: src/utils/helpers.py

import cv2
import numpy as np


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


def mask_to_frame(mask, frame_height, frame_width):
    """
    Maps a segmentation mask from the model's input space to the frame.

    YOLO letterboxes the frame: it is scaled to fit the model input and centered
    with padding. The padding has to be removed before resizing, otherwise the
    mask is squashed and shifted.

    Args:
        mask (np.ndarray): Mask at the model's input resolution (H, W).
        frame_height (int): Height of the original frame.
        frame_width (int): Width of the original frame.

    Returns:
        np.ndarray: Boolean mask of shape (frame_height, frame_width).
    """
    mask_height, mask_width = mask.shape[:2]
    gain = min(mask_height / frame_height, mask_width / frame_width)
    content_width = min(round(frame_width * gain), mask_width)
    content_height = min(round(frame_height * gain), mask_height)
    left = round((mask_width - content_width) / 2 - 0.1)
    top = round((mask_height - content_height) / 2 - 0.1)

    content = mask[top:top + content_height, left:left + content_width].astype(np.uint8)
    resized = cv2.resize(content, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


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
