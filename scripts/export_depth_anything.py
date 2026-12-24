"""Export Depth Anything V2 Small to ONNX.

    python scripts/export_depth_anything.py
    trtexec --onnx=models/depth_anything_v2_small.onnx \
            --saveEngine=models/depth_anything_v2_small.engine --fp16
"""

from pathlib import Path

import torch
from transformers import AutoModelForDepthEstimation

OUTPUT = Path("models/depth_anything_v2_small.onnx")
# Both sides must be multiples of 14. The program resizes each frame to this size.
HEIGHT, WIDTH = 280, 518


def main():
    model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").eval()
    OUTPUT.parent.mkdir(exist_ok=True)
    torch.onnx.export(model, torch.rand(1, 3, HEIGHT, WIDTH), str(OUTPUT), opset_version=16,
                      input_names=["input"], output_names=["output"])
    print(f"Saved {OUTPUT}. Next: convert it with trtexec (see the top of this file).")


if __name__ == "__main__":
    main()
