# In: export_depth_model.py

import torch
from transformers import AutoModelForDepthEstimation

def export_to_onnx():
    """
    Loads the Depth Anything model and exports it to the ONNX format
    using the correct, discovered input dimensions.
    """
    model_name = "depth-anything/Depth-Anything-V2-Small-hf"
    output_path = "models/depth_anything_v2_small.onnx"
    
    CORRECT_HEIGHT = 280 
    CORRECT_WIDTH = 518
    
    print(f"Loading model: {model_name}")
    model = AutoModelForDepthEstimation.from_pretrained(model_name)
    model.eval()

    # Create a dummy input with the correct shape and value range
    dummy_input = torch.rand(1, 3, CORRECT_HEIGHT, CORRECT_WIDTH)

    print(f"Exporting model to ONNX at: {output_path} with shape {dummy_input.shape}")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            opset_version=16,
            input_names=['input'],
            output_names=['output']
        )
        print("ONNX export complete!")
    except Exception as e:
        print(f"An error occurred during ONNX export: {e}")

if __name__ == '__main__':
    export_to_onnx()