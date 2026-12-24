# In: src/assistant/guidance.py

import numpy as np
from collections import deque

from src.utils.helpers import mask_to_frame

# --- Constants ---
# Assumed real-world height for a person used for scale calibration.
ASSUMED_PERSON_HEIGHT_METERS = 1.75
# Speed is measured over this time span. Between two single frames, the noise of
# the distance estimate is larger than the real movement.
SPEED_WINDOW_SECONDS = 0.5
# Shorter spans give no speed yet.
MIN_SPEED_SPAN_SECONDS = 0.2
# A movement smaller than this share of the object's distance counts as noise, and
# the speed is zero. It is measured in meters, not pixels: a car driving straight
# towards the camera hardly moves in the image.
MOVEMENT_DEADZONE = 0.03

# --- Module-Level State ---
# These dictionaries store the state of each tracked object between frames.
# They are managed internally by the functions in this module.
speed_history = {} 
speed_buffer = {}  

def update_scale_factor(current_factor, detection_results, depth_map, smoothed_depth_history, intrinsics):
    """
    Top-level function to dynamically calculate the scene's scale factor.
    It attempts to find a person and measure them to calibrate the scale.
    """
    # First, calculate the smoothed depths for all objects in the current frame.
    current_smoothed_depths = {}
    if detection_results.masks is not None:
        for i, box in enumerate(detection_results.boxes):
            if box.id is None: continue
            tracker_id = int(box.id[0])
            
            mask = detection_results.masks.data[i].cpu().numpy()
            raw_depth_value = get_depth_from_mask(mask, depth_map)
            
            last_ema = smoothed_depth_history.get(tracker_id)
            smoothed_depth = get_ema_smoothed_value(raw_depth_value, last_ema)
            
            current_smoothed_depths[tracker_id] = smoothed_depth
            smoothed_depth_history[tracker_id] = smoothed_depth

    # Now, try to find a person and calculate a new scale factor, passing the intrinsics.
    new_scale_factor = calculate_scale_from_person(detection_results, depth_map, current_smoothed_depths, intrinsics)
    
    # If we found a person and got a new scale, smooth it with the old one.
    if new_scale_factor is not None:
        alpha = 0.1 # Smoothing factor (lower means more smoothing).
        return alpha * new_scale_factor + (1 - alpha) * current_factor
        
    # If no person was found, just return the last known good factor.
    return current_factor

def get_ema_smoothed_value(current_value, last_ema, alpha=0.2):
    """
    Calculates the Exponential Moving Average (EMA) for a given value.
    """
    if last_ema is None:
        return current_value
    return alpha * current_value + (1 - alpha) * last_ema

def calculate_scale_from_person(detection_results, depth_map, smoothed_depths, intrinsics):
    """
    Calculates a scale factor 'S' based on the pinhole camera model.
    It uses a detected person as a real-world "ruler".
    """
    if detection_results.masks is None: return None
    map_height, map_width = depth_map.shape[:2]

    for i, box in enumerate(detection_results.boxes):
        if box.cls[0] == 0 and box.id is not None:
            tracker_id = int(box.id[0])
            person_depth = smoothed_depths.get(tracker_id)
            if person_depth is None: continue

            mask = detection_results.masks.data[i].cpu().numpy()
            person_pixels_y, _ = np.where(mask_to_frame(mask, map_height, map_width))
            if len(person_pixels_y) == 0: continue
            pixel_height = np.max(person_pixels_y) - np.min(person_pixels_y) + 1

            if person_depth <= 0: continue

            # Based on similar triangles: Scale = (RealHeight * FocalLength * RelativeDepth) / PixelHeight
            # This now uses the passed, correctly-scaled 'intrinsics.fy' value.
            scale_factor = (ASSUMED_PERSON_HEIGHT_METERS * intrinsics.fy * person_depth) / pixel_height
            
            if 50 < scale_factor < 5000: # Broadened the sanity check range
                return scale_factor
            
    return None

def get_depth_from_mask(mask, depth_map):
    """
    Calculates the median depth value from the area defined by a segmentation mask.
    """
    target_height, target_width = depth_map.shape[:2]
    object_depths = depth_map[mask_to_frame(mask, target_height, target_width)]
    
    if object_depths.size == 0: return 0.0
    
    return np.median(object_depths)

def convert_to_meters(relative_depth, scaling_factor):
    """
    Converts the model's relative (inverse) depth value to meters.
    """
    if relative_depth <= 0: return float('inf')
    return scaling_factor / relative_depth

def _calculate_instant_speed(tracker_id, current_pos_3d, current_time):
    """
    (Internal helper function) Speed in km/h from the movement over the last half second.
    Returns None when there is nothing new to measure.
    """
    samples = speed_history.setdefault(tracker_id, deque())
    # Same detection drawn again (detection runs every N frames): no new motion.
    if samples and current_time <= samples[-1][1]:
        return None
    samples.append((current_pos_3d, current_time))
    while len(samples) > 2 and samples[1][1] <= current_time - SPEED_WINDOW_SECONDS:
        samples.popleft()

    previous_pos_3d, previous_time = samples[0]
    time_delta_seconds = current_time - previous_time
    if time_delta_seconds < MIN_SPEED_SPAN_SECONDS:
        return None
    distance_meters = np.linalg.norm(np.array(current_pos_3d) - np.array(previous_pos_3d))
    if distance_meters < MOVEMENT_DEADZONE * abs(current_pos_3d[2]):
        return 0.0
    return distance_meters / time_delta_seconds * 3.6

def get_smoothed_speed(tracker_id, current_pos_3d, current_time):
    """
    Calculates and returns a smoothed speed value for a tracked object.

    current_time is when the frame was captured, in seconds. For a video file
    it must be the position in the video, not the time spent processing it.
    """
    instant_speed_kph = _calculate_instant_speed(tracker_id, current_pos_3d, current_time)

    speed_deque = speed_buffer.setdefault(tracker_id, deque(maxlen=5))
    if instant_speed_kph is not None:
        speed_deque.append(instant_speed_kph)

    return np.mean(speed_deque) if speed_deque else None
