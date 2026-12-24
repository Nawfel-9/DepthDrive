import cv2
import numpy as np


def resize_to_width(image, width):
    """Resizes an image to the given width and keeps its proportions."""
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height))


def mask_to_frame(mask, frame_height, frame_width):
    """
    Converts a mask from the model's input size to a boolean mask of the frame.

    YOLO scales the frame to fit its input and centers it with padding. The padding
    has to be removed before resizing, otherwise the mask is squashed and shifted.
    """
    mask_height, mask_width = mask.shape
    gain = min(mask_height / frame_height, mask_width / frame_width)
    width = min(round(frame_width * gain), mask_width)
    height = min(round(frame_height * gain), mask_height)
    left = round((mask_width - width) / 2 - 0.1)
    top = round((mask_height - height) / 2 - 0.1)

    content = mask[top:top + height, left:left + width].astype(np.uint8)
    return cv2.resize(content, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST).astype(bool)
