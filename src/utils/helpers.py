# In: src/utils/helpers.py

import cv2
import psutil
import torch
import gc

def resize_with_aspect_ratio(image, width):
    """
    Resizes an image to a specific width while maintaining the aspect ratio.
    """
    # Get the original image's dimensions
    original_height, original_width = image.shape[:2]
    
    # Calculate the aspect ratio
    if original_width == 0:
        return image # Avoid division by zero
    aspect_ratio = original_height / original_width
    
    # Calculate the new height based on the new width and aspect ratio
    new_height = int(width * aspect_ratio)
    
    # Resize and return the image
    return cv2.resize(image, (width, new_height))

def reproject_to_3d(u, v, depth, intrinsics):
    """
    Reprojects a 2D pixel (u, v) with a given depth into 3D space (X, Y, Z).
    This uses the pinhole camera model formulas.

    Args:
        u (int): The horizontal pixel coordinate.
        v (int): The vertical pixel coordinate.
        depth (float): The depth value at that pixel.
        intrinsics (CameraIntrinsics): The scaled camera intrinsics object.

    Returns:
        A tuple (X, Y, Z) representing the 3D coordinates.
    """
    # Formula: X = (u - cx) * Z / fx
    X = (u - intrinsics.cx) * depth / intrinsics.fx
    Y = (v - intrinsics.cy) * depth / intrinsics.fy
    Z = depth
    
    return X, Y, Z

def monitor_resources():
    """
    Prints the current CPU, RAM, and GPU memory usage to the console.
    Also forces garbage collection to free up memory, which can be helpful
    during long-running processes.
    """
    # Get CPU usage percentage
    cpu_percent = psutil.cpu_percent()
    
    # Get virtual memory (RAM) usage
    memory = psutil.virtual_memory()
    memory_percent = memory.percent
    
    # Print basic stats, using end="" to keep the output on one line
    print(f"--- System Stats: CPU: {cpu_percent}% | RAM: {memory_percent}%", end="")
    
    # Get GPU memory stats if PyTorch and CUDA are available
    if torch.cuda.is_available():
        # Force Python's garbage collector to run
        gc.collect()
        # Empty PyTorch's unused memory cache to get a more accurate reading
        torch.cuda.empty_cache()
        
        gpu_memory_alloc = torch.cuda.memory_allocated() / 1024**2 # In MB
        gpu_memory_cached = torch.cuda.memory_reserved() / 1024**2 # In MB
        print(f" | GPU Mem (Alloc/Cached): {gpu_memory_alloc:.1f}MB / {gpu_memory_cached:.1f}MB ---")
    else:
        # If no GPU, just end the line
        print(" ---")