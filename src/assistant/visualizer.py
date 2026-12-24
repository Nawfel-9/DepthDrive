import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_objects(frame, objects):
    """Draws the trail, distance and speed of each object on the frame."""
    for item in objects:
        cv2.polylines(frame, [np.array(item.trail)], isClosed=False, color=(0, 255, 255), thickness=2)

        text = f"ID: {item.id} | {item.distance:.1f}m"
        if item.speed is not None:
            text += f" | {item.speed:.1f} km/h"
        left, top = item.box[:2]
        (width, height), _ = cv2.getTextSize(text, FONT, 0.5, 1)
        cv2.rectangle(frame, (left, top - height - 10), (left + width + 5, top), (0, 0, 0), cv2.FILLED)
        cv2.putText(frame, text, (left + 2, top - 7), FONT, 0.5, (0, 255, 0), 1)


def draw_status(frame, fps, scale):
    """Draws the frame rate and the current scale in the corner."""
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), FONT, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"Scale Factor: {scale:.2f}", (10, 70), FONT, 1, (0, 0, 255), 2)
