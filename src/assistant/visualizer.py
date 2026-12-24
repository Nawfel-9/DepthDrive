# In: src/assistant/visualizer.py

import cv2
import numpy as np
from collections import deque

# Import the functions we need from our other modules
from src.assistant.guidance import get_smoothed_speed, convert_to_meters, get_depth_from_mask
from src.utils.helpers import reproject_to_3d

def draw_object_details(frame, detection_results, depth_map, scale_factor, track_history, distance_buffer, intrinsics, frame_time):
    """
    Processes each detected object to draw its trail, distance, and speed.
    frame_time is the capture time (seconds) of the frame the detections come from.
    """
    if detection_results.masks is None:
        return frame

    for i, box in enumerate(detection_results.boxes):
        if box.id is None:
            continue
        tracker_id = int(box.id[0])

        # --- Data Calculation ---
        mask = detection_results.masks.data[i].cpu().numpy()
        depth_value = get_depth_from_mask(mask, depth_map)
        raw_distance = convert_to_meters(depth_value, scale_factor)
        
        distance_deque = distance_buffer.setdefault(tracker_id, deque(maxlen=10))
        distance_deque.append(raw_distance)
        smoothed_distance = np.mean(distance_deque)
        
        x1, y1, x2, y2 = [int(val) for val in box.xyxy[0]]
        center_point_2d = ((x1 + x2) // 2, (y1 + y2) // 2)
        
        # --- REFACTOR ---
        # Replace the manual 3D calculation with a call to our clean helper function.
        current_pos_meters = reproject_to_3d(
            center_point_2d[0], center_point_2d[1], smoothed_distance, intrinsics
        )
        
        speed_kph = get_smoothed_speed(tracker_id, current_pos_meters, center_point_2d, frame_time)
        
        # --- Drawing ---
        history = track_history.setdefault(tracker_id, deque(maxlen=20))
        history.append(center_point_2d)
        if len(history) > 1:
            cv2.polylines(frame, [np.array(history)], isClosed=False, color=(0, 255, 255), thickness=2)

        info_text = f"ID: {tracker_id} | {smoothed_distance:.1f}m"
        if speed_kph is not None:
            info_text += f" | {speed_kph:.1f} km/h"
        
        font_scale = 0.5
        font_thickness = 1
        (text_width, text_height), _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        
        # Draw a black filled rectangle for the text background
        cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width + 5, y1), (0, 0, 0), cv2.FILLED)
        cv2.putText(frame, info_text, (x1 + 2, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), font_thickness)

    return frame

def draw_debug_text(frame, fps, scale_factor):
    """
    Draws FPS and Scale Factor onto the display frame.
    """
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    if scale_factor:
        cv2.putText(frame, f"Scale Factor: {scale_factor:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return frame