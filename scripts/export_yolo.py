# scripts/export_yolo.py
#
# Exports the YOLO11n-seg PyTorch model to a TensorRT .engine file.
# The resulting .engine file is written to the same directory as MODEL_PATH.
#
# Usage (from the repo root):
#   python scripts/export_yolo.py

from ultralytics import YOLO

# --- Configuration ---
MODEL_PATH = "models/yolo11n-seg.pt"

# Target device for TensorRT compilation.
#   Jetson DLA accelerator: "dla:0"
#   Desktop / standard CUDA GPU: 0
DEVICE = "dla:0"


def export_yolo_to_engine():
    """Loads the YOLO11n-seg PyTorch model and exports it to a TensorRT engine."""
    print(f"Loading model from: {MODEL_PATH}")
    try:
        model = YOLO(MODEL_PATH)
        print("Exporting to TensorRT engine format. This may take several minutes...")
        model.export(format="engine", device=DEVICE, half=True)
        print("Export complete! The .engine file has been saved alongside the source model.")
    except Exception as e:
        print(f"An error occurred during export: {e}")


if __name__ == '__main__':
    export_yolo_to_engine()
