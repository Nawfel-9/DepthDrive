# In: export_yolo_model.py

from ultralytics import YOLO

# --- Configuration ---
# Make sure this path points to your original PyTorch model file
MODEL_PATH = "models/yolo11n-seg.pt"

def export_yolo_to_engine():
    """
    Loads a YOLOv8 PyTorch model and exports it to the TensorRT format.
    """
    print(f"Loading model from: {MODEL_PATH}")
    try:
        # Load your trained PyTorch model
        model = YOLO(MODEL_PATH)
        
        print("Exporting model to TensorRT engine format. This may take several minutes...")
        
        # The .export() method handles the entire conversion process
        model.export(format="engine", device="dla:0", half=True)
        
        print("Export complete!")
        print(f"A new .engine file has been created in the '{MODEL_PATH}' directory.")
        
    except Exception as e:
        print(f"An error occurred during export: {e}")


if __name__ == '__main__':
    export_yolo_to_engine()