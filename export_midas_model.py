import torch
import os

def create_midas_onnx():
    """
    Downloads the MiDaS model and converts it to the ONNX format.
    """
    print("[1/2] Loading MiDaS_small model from PyTorch Hub...")
    try:
        # Load the MiDaS model
        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        model.eval()
        print("      ...Model loaded successfully.")
    except Exception as e:
        print(f"      ...Error loading model: {e}")
        return

    # Create a dummy input tensor with the shape the model expects
    dummy_input = torch.randn(1, 3, 256, 256, requires_grad=True)

    # Define the output path
    output_dir = "models"
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, "midas_small.onnx")

    print(f"[2/2] Exporting model to ONNX at '{onnx_path}'...")
    try:
        # Export the model
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=11,
            input_names=['input'],
            output_names=['output']
        )
        print("--- SUCCESS! ---")
        print(f"MiDaS ONNX file created at: {onnx_path}")
    except Exception as e:
        print(f"--- FAILED ---")
        print(f"      ...Error during ONNX export: {e}")


if __name__ == '__main__':
    create_midas_onnx()