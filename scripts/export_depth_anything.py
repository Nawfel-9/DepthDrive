# scripts/export_depth_anything.py
#
# Exports the Depth Anything V2 Small model to ONNX format.
#
# After this step, convert the .onnx to a TensorRT .engine using trtexec:
#
#   trtexec \
#     --onnx=models/depth_anything_v2_small.onnx \
#     --saveEngine=models/depth_anything_v2_small.engine \
#     --fp16
#
# NOTE: The trtexec flags above are representative. Verify them against your
# TensorRT version, hardware (DLA vs GPU), and desired precision.
#
# Usage (from the repo root):
#   python scripts/export_depth_anything.py

import torch
from transformers import AutoModelForDepthEstimation

MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
OUTPUT_PATH = "models/depth_anything_v2_small.onnx"

# Input dimensions expected by Depth Anything V2 Small.
INPUT_HEIGHT = 280
INPUT_WIDTH = 518


def export_to_onnx():
    """Downloads the Depth Anything V2 Small model and exports it to ONNX."""
    print(f"Loading model: {MODEL_NAME}")
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_NAME)
    model.eval()

    dummy_input = torch.rand(1, 3, INPUT_HEIGHT, INPUT_WIDTH)
    print(f"Exporting to ONNX at: {OUTPUT_PATH}  (input shape: {tuple(dummy_input.shape)})")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            OUTPUT_PATH,
            opset_version=16,
            input_names=['input'],
            output_names=['output'],
        )
        print(f"ONNX export complete: {OUTPUT_PATH}")
        print("Next step: convert to TensorRT engine with trtexec (see file header).")
    except Exception as e:
        print(f"An error occurred during ONNX export: {e}")


if __name__ == '__main__':
    export_to_onnx()
