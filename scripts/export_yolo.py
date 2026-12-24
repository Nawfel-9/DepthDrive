"""Export YOLO11n-seg to a TensorRT engine, saved next to the model.

    python scripts/export_yolo.py
"""

from ultralytics import YOLO

MODEL = "models/yolo11n-seg.pt"
DEVICE = "dla:0"  # Jetson accelerator. Use 0 on a computer with an NVIDIA card.


if __name__ == "__main__":
    YOLO(MODEL).export(format="engine", device=DEVICE, half=True)
