# scripts/export_midas.py
#
# Downloads MiDaS Small from PyTorch Hub and exports it to ONNX format.
#
# After this step, convert the .onnx to a TensorRT .engine using trtexec:
#
#   trtexec \
#     --onnx=models/midas_small.onnx \
#     --saveEngine=models/midas_small.engine \
#     --fp16
#
# NOTE: The trtexec flags above are representative. Verify them against your
# TensorRT version and desired precision settings.
#
# Usage (from the repo root):
#   python scripts/export_midas.py

import os
import torch

OUTPUT_DIR = "models"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "midas_small.onnx")


def export_midas_to_onnx():
    """Downloads MiDaS Small from PyTorch Hub and exports it to ONNX."""
    print("[1/2] Loading MiDaS_small model from PyTorch Hub...")
    try:
        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        model.eval()
        print("      Model loaded successfully.")
    except Exception as e:
        print(f"      Error loading model: {e}")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dummy_input = torch.randn(1, 3, 256, 256, requires_grad=True)

    print(f"[2/2] Exporting model to ONNX at: {OUTPUT_PATH}")
    try:
        torch.onnx.export(
            model,
            dummy_input,
            OUTPUT_PATH,
            export_params=True,
            opset_version=11,
            input_names=['input'],
            output_names=['output'],
        )
        print(f"ONNX export complete: {OUTPUT_PATH}")
        print("Next step: convert to TensorRT engine with trtexec (see file header).")
    except Exception as e:
        print(f"An error occurred during ONNX export: {e}")


if __name__ == '__main__':
    export_midas_to_onnx()
